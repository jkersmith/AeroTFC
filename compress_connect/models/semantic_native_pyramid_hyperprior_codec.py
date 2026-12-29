"""Native-scale semantic synthesis for the V15 split Hyperprior codec."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .semantic_pyramid_hyperprior_codec import _SemanticResidualBlock
from .task_hyperprior_codec import GDN, _synthesis_conv


class NativePyramidSemanticHyperpriorDecoder(nn.Module):
    """Recover separate P3/P4/P5 features from one compact semantic code."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 8,
        feature_channels: int = 128,
        semantic_hidden_channels: int = 32,
        semantic_pyramid_channels: Sequence[int] = (12, 8, 4),
        conditioning_channels: int = 32,
        semantic_classes: int = 4,
        conditioning_detach: bool = False,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        if len(semantic_pyramid_channels) != 3:
            raise ValueError("semantic_pyramid_channels must contain P3/P4/P5")
        p3_channels, p4_channels, p5_channels = (
            int(value) for value in semantic_pyramid_channels
        )
        if min(p3_channels, p4_channels, p5_channels) <= 0:
            raise ValueError("all semantic pyramid channels must be positive")

        n = int(feature_channels)
        hidden = int(semantic_hidden_channels)
        c = int(conditioning_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_pyramid_channels = (
            p3_channels,
            p4_channels,
            p5_channels,
        )
        self.semantic_feature_channels = sum(self.semantic_pyramid_channels)
        self.semantic_classes = int(semantic_classes)
        self.conditioning_detach = bool(conditioning_detach)

        # Names and shapes remain compatible with the accepted V13 base.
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

        self.semantic_stem_h8 = nn.Sequential(
            nn.Conv2d(self.task_channels_h8, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_down_h16 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_down_h32 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_topdown_h16 = _SemanticResidualBlock(hidden)
        self.semantic_topdown_h8 = _SemanticResidualBlock(hidden)
        self.semantic_p3_head = nn.Conv2d(hidden, p3_channels, 1)
        self.semantic_p4_head = nn.Conv2d(hidden, p4_channels, 1)
        self.semantic_p5_head = nn.Conv2d(hidden, p5_channels, 1)

        self.semantic_to_film = nn.Sequential(
            nn.Conv2d(p4_channels, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, 2 * self.base_channels, 1),
        )
        self.semantic_to_h8 = nn.Sequential(
            nn.Conv2d(p3_channels, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, n, 1),
        )
        self.semantic_class_heads = nn.ModuleList(
            nn.Conv2d(channels, self.semantic_classes, 1)
            for channels in self.semantic_pyramid_channels
        )
        self.conditioning_gain = nn.Parameter(torch.tensor(0.1))

        # V13 base reconstruction is reproduced exactly after initialization.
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

    def semantic_features(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        code_h8 = self.semantic_code(y_hat)
        lateral_h8 = self.semantic_stem_h8(code_h8)
        lateral_h16 = self.semantic_down_h16(lateral_h8)
        context_h32 = self.semantic_down_h32(lateral_h16)
        features_h16 = self.semantic_topdown_h16(
            lateral_h16
            + F.interpolate(
                context_h32,
                size=lateral_h16.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        features_h8 = self.semantic_topdown_h8(
            lateral_h8
            + F.interpolate(
                features_h16,
                size=lateral_h8.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        return (
            self.semantic_p3_head(features_h8),
            self.semantic_p4_head(features_h16),
            self.semantic_p5_head(context_h32),
        )

    def semantic_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        pyramid = self.semantic_features(y_hat)
        output_size = pyramid[0].shape[-2:]
        logits = []
        for head, feature in zip(self.semantic_class_heads, pyramid):
            value = head(feature)
            if value.shape[-2:] != output_size:
                value = F.interpolate(
                    value,
                    size=output_size,
                    mode="bilinear",
                    align_corners=False,
                )
            logits.append(value)
        return sum(logits) / len(logits)

    def _condition_base(
        self, base: torch.Tensor, p4: torch.Tensor
    ) -> torch.Tensor:
        scale, bias = self.semantic_to_film(p4).chunk(2, dim=1)
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        return base * (1.0 + gain * torch.tanh(scale)) + gain * bias

    def decode_base(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.base_synthesis(y_hat[:, :self.base_channels])

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base, _ = self.split_latent(y_hat)
        p3, p4, _ = self.semantic_features(y_hat)
        # The compact semantic representation is trained against frozen
        # detector features.  Optionally isolate it from the conflicting RGB
        # reconstruction/task gradient while still training the two injection
        # mappings below.
        conditioning_p3 = p3.detach() if self.conditioning_detach else p3
        conditioning_p4 = p4.detach() if self.conditioning_detach else p4
        features_h8 = self.base_synthesis[1](
            self.base_synthesis[0](
                self._condition_base(base, conditioning_p4)
            )
        )
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        features_h8 = (
            features_h8 + gain * self.semantic_to_h8(conditioning_p3)
        )
        value = features_h8
        for layer in self.base_synthesis[2:]:
            value = layer(value)
        return value
