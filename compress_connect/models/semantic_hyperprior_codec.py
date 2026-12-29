"""Task-semantic Hyperprior transforms used by the V12 codec.

The semantic stream is dense but deliberately narrow.  Unlike the V11 RGB
residual branch, it does not paint a second image.  It conditions the shared
image synthesis transform at H/16 and H/8, so every transmitted semantic
symbol must improve the same representation used by the base reconstruction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


class SemanticHyperpriorEncoder(nn.Module):
    """Shared image analysis with a compact, class-supervised semantic stream."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 4,
        feature_channels: int = 128,
        semantic_classes: int = 4,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_classes = int(semantic_classes)
        if self.task_channels_h8 <= 0:
            raise ValueError("semantic_channels_h8 must be positive")
        if self.semantic_classes <= 0:
            raise ValueError("semantic_classes must be positive")
        self.packed_task_channels = 4 * self.task_channels_h8

        # Names and shapes intentionally match V11 for partial initialization.
        self.shared = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
        )
        self.base_head = _analysis_conv(n, self.base_channels)

        self.semantic_refine = nn.Sequential(
            nn.Conv2d(n, n, 5, padding=2, groups=n),
            nn.Conv2d(n, n, 1),
            nn.GELU(),
            nn.Conv2d(n, self.task_channels_h8, 3, padding=1),
        )
        self.semantic_class_head = nn.Conv2d(
            self.task_channels_h8, self.semantic_classes, 1
        )

    @property
    def latent_channels(self) -> int:
        return self.base_channels + self.packed_task_channels

    def forward(
        self,
        x: torch.Tensor,
        _task_gate_h8: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        features_h8 = self.shared(x)
        base = self.base_head(features_h8)
        semantic = self.semantic_refine(features_h8)
        if _task_gate_h8 is not None:
            semantic = semantic * F.interpolate(
                _task_gate_h8.float(),
                size=semantic.shape[-2:],
                mode="nearest",
            )
        class_logits = (
            self.semantic_class_head(semantic) if compute_aux else None
        )
        foreground = (
            torch.sigmoid(class_logits).amax(dim=1, keepdim=True)
            if class_logits is not None else None
        )
        packed = F.pixel_unshuffle(semantic, 2)
        return torch.cat((base, packed), dim=1), foreground, class_logits


class SemanticHyperpriorDecoder(nn.Module):
    """Condition image synthesis on the decoded semantic representation."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 4,
        feature_channels: int = 128,
        conditioning_channels: int = 32,
        semantic_classes: int = 4,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        c = int(conditioning_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_classes = int(semantic_classes)

        # Keep the V11 base decoder layout and state-dict names compatible.
        self.base_synthesis = nn.Sequential(
            _synthesis_conv(self.base_channels, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, 3),
        )

        self.semantic_to_film = nn.Sequential(
            nn.Conv2d(self.task_channels_h8, c, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c, 2 * self.base_channels, 1),
        )
        self.semantic_to_h8 = nn.Sequential(
            nn.Conv2d(self.task_channels_h8, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, n, 1),
        )
        self.semantic_class_head = nn.Conv2d(
            self.task_channels_h8, self.semantic_classes, 1
        )
        self.conditioning_gain = nn.Parameter(torch.tensor(0.1))

        # V12 can be initialized from a trained base codec without changing its
        # first reconstruction.  Gradients immediately train these projections.
        nn.init.zeros_(self.semantic_to_film[-1].weight)
        nn.init.zeros_(self.semantic_to_film[-1].bias)
        nn.init.zeros_(self.semantic_to_h8[-1].weight)
        nn.init.zeros_(self.semantic_to_h8[-1].bias)

    def split_latent(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = y_hat[:, :self.base_channels]
        packed_semantic = y_hat[:, self.base_channels:]
        expected = 4 * self.task_channels_h8
        if packed_semantic.shape[1] != expected:
            raise ValueError(
                f"expected {expected} packed semantic channels, got "
                f"{packed_semantic.shape[1]}"
            )
        return base, packed_semantic

    def _condition_base(
        self, base: torch.Tensor, semantic_h8: torch.Tensor
    ) -> torch.Tensor:
        scale, bias = self.semantic_to_film(semantic_h8).chunk(2, dim=1)
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        return base * (1.0 + gain * torch.tanh(scale)) + gain * bias

    def decode_base(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Decode only the base channels for initialization diagnostics."""
        return self.base_synthesis(y_hat[:, :self.base_channels])

    def semantic_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Class responses decoded exclusively from transmitted symbols."""
        return self.semantic_class_head(self.semantic_features(y_hat))

    def semantic_features(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Return the H/8 semantic representation carried in the bitstream."""
        _, packed_semantic = self.split_latent(y_hat)
        return F.pixel_shuffle(packed_semantic, 2)

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base, _ = self.split_latent(y_hat)
        semantic_h8 = self.semantic_features(y_hat)
        features_h8 = self.base_synthesis[1](
            self.base_synthesis[0](self._condition_base(base, semantic_h8))
        )
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        features_h8 = features_h8 + gain * self.semantic_to_h8(semantic_h8)
        value = features_h8
        for layer in self.base_synthesis[2:]:
            value = layer(value)
        return value
