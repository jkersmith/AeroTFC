"""Multi-scale semantic transforms for the V14 split Hyperprior codec.

The transmitted semantic tensor is a compact code, not a detector feature.
The encoder builds that code from an H/8-H/16-H/32 pyramid and the decoder
expands the quantized code into a wider feature used for distillation and RGB
conditioning.  The reconstruction base keeps the V13 module names and shapes
so a trained base checkpoint can initialize V14 without retraining it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


class _SemanticResidualBlock(nn.Module):
    """Low-cost spatial mixing without batch-dependent statistics."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, 2 * channels, 1),
            nn.GELU(),
            nn.Conv2d(2 * channels, channels, 1),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.scale.tanh() * self.layers(value)


class PyramidSemanticHyperpriorEncoder(nn.Module):
    """V13-compatible base analysis plus a detector-like semantic pyramid."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 8,
        feature_channels: int = 128,
        semantic_hidden_channels: int = 32,
        semantic_classes: int = 4,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        hidden = int(semantic_hidden_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_classes = int(semantic_classes)
        if min(self.task_channels_h8, hidden, self.semantic_classes) <= 0:
            raise ValueError("semantic channel counts and classes must be positive")
        self.packed_task_channels = 4 * self.task_channels_h8

        # These names and shapes match V13 base checkpoints exactly.
        self.shared = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
        )
        self.base_head = _analysis_conv(n, self.base_channels)

        self.semantic_lateral_h8 = nn.Conv2d(n, hidden, 1)
        self.semantic_lateral_h16 = nn.Conv2d(self.base_channels, hidden, 1)
        self.semantic_context_h32 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_fuse_h16 = _SemanticResidualBlock(hidden)
        self.semantic_fuse_h8 = nn.Sequential(
            _SemanticResidualBlock(hidden),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_code_head = nn.Conv2d(
            hidden, self.task_channels_h8, 1
        )
        self.semantic_class_head = nn.Conv2d(
            hidden, self.semantic_classes, 1
        )

    @property
    def latent_channels(self) -> int:
        return self.base_channels + self.packed_task_channels

    def _shared_pyramid(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = x
        for layer in self.shared:
            value = layer(value)
        features_h8 = value
        base_h16 = self.base_head(features_h8)
        return features_h8, base_h16

    def forward(
        self,
        x: torch.Tensor,
        task_gate_h8: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        features_h8, base_h16 = self._shared_pyramid(x)
        pyramid_h8 = self.semantic_lateral_h8(features_h8)
        pyramid_h16 = self.semantic_lateral_h16(base_h16)
        pyramid_h32 = self.semantic_context_h32(pyramid_h16)
        pyramid_h16 = self.semantic_fuse_h16(
            pyramid_h16
            + F.interpolate(
                pyramid_h32,
                size=pyramid_h16.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        pyramid_h8 = self.semantic_fuse_h8(
            pyramid_h8
            + F.interpolate(
                pyramid_h16,
                size=pyramid_h8.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        if task_gate_h8 is not None:
            gate = F.interpolate(
                task_gate_h8.float(),
                size=pyramid_h8.shape[-2:],
                mode="nearest",
            )
            pyramid_h8 = pyramid_h8 * gate
        semantic_code = self.semantic_code_head(pyramid_h8)
        class_logits = (
            self.semantic_class_head(pyramid_h8) if compute_aux else None
        )
        foreground = (
            torch.sigmoid(class_logits).amax(dim=1, keepdim=True)
            if class_logits is not None else None
        )
        packed = F.pixel_unshuffle(semantic_code, 2)
        return torch.cat((base_h16, packed), dim=1), foreground, class_logits


class PyramidSemanticHyperpriorDecoder(nn.Module):
    """Decode compact semantic symbols before task and RGB conditioning."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 8,
        feature_channels: int = 128,
        semantic_hidden_channels: int = 32,
        semantic_feature_channels: int = 24,
        conditioning_channels: int = 32,
        semantic_classes: int = 4,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        hidden = int(semantic_hidden_channels)
        feature_out = int(semantic_feature_channels)
        c = int(conditioning_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_feature_channels = feature_out
        self.semantic_classes = int(semantic_classes)
        if min(hidden, feature_out, c) <= 0:
            raise ValueError("semantic decoder channel counts must be positive")

        # These names and shapes match V13 base checkpoints exactly.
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

        self.semantic_synthesis = nn.Sequential(
            nn.Conv2d(self.task_channels_h8, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
            _SemanticResidualBlock(hidden),
            nn.Conv2d(hidden, feature_out, 1),
        )
        self.semantic_to_film = nn.Sequential(
            nn.Conv2d(feature_out, c, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c, 2 * self.base_channels, 1),
        )
        self.semantic_to_h8 = nn.Sequential(
            nn.Conv2d(feature_out, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, n, 1),
        )
        self.semantic_class_head = nn.Conv2d(
            feature_out, self.semantic_classes, 1
        )
        self.conditioning_gain = nn.Parameter(torch.tensor(0.1))

        # Loading a base checkpoint must initially reproduce its RGB output.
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

    def semantic_code(self, y_hat: torch.Tensor) -> torch.Tensor:
        _, packed_semantic = self.split_latent(y_hat)
        return F.pixel_shuffle(packed_semantic, 2)

    def semantic_features(self, y_hat: torch.Tensor) -> torch.Tensor:
        """Return learned task features reconstructed from transmitted code."""
        return self.semantic_synthesis(self.semantic_code(y_hat))

    def semantic_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.semantic_class_head(self.semantic_features(y_hat))

    def _condition_base(
        self, base: torch.Tensor, semantic_features: torch.Tensor
    ) -> torch.Tensor:
        scale, bias = self.semantic_to_film(semantic_features).chunk(2, dim=1)
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        return base * (1.0 + gain * torch.tanh(scale)) + gain * bias

    def decode_base(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.base_synthesis(y_hat[:, :self.base_channels])

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base, _ = self.split_latent(y_hat)
        semantic_features = self.semantic_features(y_hat)
        features_h8 = self.base_synthesis[1](
            self.base_synthesis[0](
                self._condition_base(base, semantic_features)
            )
        )
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        features_h8 = (
            features_h8 + gain * self.semantic_to_h8(semantic_features)
        )
        value = features_h8
        for layer in self.base_synthesis[2:]:
            value = layer(value)
        return value
