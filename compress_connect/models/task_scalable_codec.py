"""Task-scalable analysis and synthesis transforms for the V3-V7 codecs.

The base latent represents the complete image at H/16. A small detail branch
retains H/8 target evidence and is packed into H/16 with pixel-unshuffle, so
the existing entropy coder can carry both layers in one tensor/bitstream.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(channels: int, preferred: int = 8) -> int:
    return max(1, math.gcd(int(channels), int(preferred)))


class ResidualBlock(nn.Module):
    """Batch-size-independent residual refinement."""

    def __init__(self, channels: int):
        super().__init__()
        groups = _groups(channels)
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.body(x))


class DownsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 5, stride=2, padding=2),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TaskScalableEncoder(nn.Module):
    """Encode a global H/16 base and a saliency-gated H/8 detail layer."""

    def __init__(self, latent_channels: int = 128, detail_channels: int = 16):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        if detail_channels <= 0 or base_channels < 32:
            raise ValueError(
                "latent_channels must leave at least 32 base channels after "
                "packing four detail sub-pixels"
            )
        self.latent_channels = int(latent_channels)
        self.detail_channels = int(detail_channels)
        self.base_channels = base_channels

        self.down1 = DownsampleBlock(3, 40)       # H/2
        self.down2 = DownsampleBlock(40, 64)      # H/4
        self.down3 = DownsampleBlock(64, 96)      # H/8
        self.base_down = DownsampleBlock(96, base_channels)  # H/16
        self.detail_head = nn.Sequential(
            nn.Conv2d(96, detail_channels, 3, padding=1),
            nn.GroupNorm(_groups(detail_channels), detail_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(detail_channels),
        )

    def forward(self, x: torch.Tensor, saliency_h8: torch.Tensor) -> torch.Tensor:
        features = self.down3(self.down2(self.down1(x)))
        if saliency_h8.shape[-2:] != features.shape[-2:]:
            saliency_h8 = F.interpolate(
                saliency_h8,
                size=features.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        # One H/8 context cell around a response protects target boundaries.
        context_gate = F.max_pool2d(saliency_h8, 3, stride=1, padding=1)
        detail = self.detail_head(features) * context_gate
        detail_packed = F.pixel_unshuffle(detail, 2)
        base = self.base_down(features)
        return torch.cat((base, detail_packed), dim=1)


class TaskScalableDecoder(nn.Module):
    """Decode the global base and inject sparse detail at H/8."""

    def __init__(self, latent_channels: int = 128, detail_channels: int = 16):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        if detail_channels <= 0 or base_channels < 32:
            raise ValueError("invalid V3 latent/detail channel allocation")
        self.base_channels = base_channels
        self.detail_channels = int(detail_channels)

        self.base_up = UpsampleBlock(base_channels, 96)  # H/16 -> H/8
        self.detail_projection = nn.Sequential(
            nn.Conv2d(detail_channels, 96, 3, padding=1),
            nn.GroupNorm(_groups(96), 96),
            nn.SiLU(inplace=True),
        )
        self.fusion = ResidualBlock(96)
        self.up_h4 = UpsampleBlock(96, 64)
        self.up_h2 = UpsampleBlock(64, 40)
        self.up_h1 = UpsampleBlock(40, 24)
        self.head = nn.Conv2d(24, 3, 3, padding=1)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        base = latent[:, :self.base_channels]
        detail_packed = latent[:, self.base_channels:]
        detail = F.pixel_shuffle(detail_packed, 2)
        features = self.fusion(
            self.base_up(base) + self.detail_projection(detail)
        )
        features = self.up_h4(features)
        features = self.up_h2(features)
        features = self.up_h1(features)
        return self.head(features)


class RateConditionedAffine(nn.Module):
    """Low-cost feature modulation for one transmitted rate profile."""

    def __init__(self, channels: int, condition_features: int = 3):
        super().__init__()
        hidden = max(16, min(64, int(channels) // 2))
        self.projection = nn.Sequential(
            nn.Linear(condition_features, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2 * int(channels)),
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(
        self, features: torch.Tensor, condition: torch.Tensor | None
    ) -> torch.Tensor:
        if condition is None:
            return features
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)
        if condition.shape[0] == 1 and features.shape[0] > 1:
            condition = condition.expand(features.shape[0], -1)
        if condition.shape[0] != features.shape[0]:
            raise ValueError("rate condition batch size must match feature batch")
        parameters = self.projection(condition.to(features.dtype))
        scale, bias = parameters.chunk(2, dim=1)
        scale = 0.25 * torch.tanh(scale).unsqueeze(-1).unsqueeze(-1)
        bias = bias.unsqueeze(-1).unsqueeze(-1)
        return features * (1.0 + scale) + bias


class BudgetedTaskScalableEncoder(nn.Module):
    """V4 analysis transform with a wider base and pre-encoding sparse detail."""

    def __init__(self, latent_channels: int = 128, detail_channels: int = 8):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        if detail_channels <= 0 or base_channels < 64:
            raise ValueError(
                "V4 requires at least 64 global base channels after packing "
                "four detail sub-pixels"
            )
        self.latent_channels = int(latent_channels)
        self.detail_channels = int(detail_channels)
        self.base_channels = base_channels

        self.down1 = DownsampleBlock(3, 40)
        self.down2 = DownsampleBlock(40, 64)
        self.down3 = DownsampleBlock(64, 96)
        self.rate_modulation = RateConditionedAffine(96)
        self.base_down = DownsampleBlock(96, base_channels)
        self.detail_head = nn.Sequential(
            nn.Conv2d(96, detail_channels, 3, padding=1),
            nn.GroupNorm(_groups(detail_channels), detail_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(detail_channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        detail_gate_h8: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.down3(self.down2(self.down1(x)))
        features = self.rate_modulation(features, rate_condition)
        if detail_gate_h8.shape[-2:] != features.shape[-2:]:
            detail_gate_h8 = F.interpolate(
                detail_gate_h8, size=features.shape[-2:], mode="nearest"
            )
        detail = self.detail_head(features) * detail_gate_h8
        detail_packed = F.pixel_unshuffle(detail, 2)
        base = self.base_down(features)
        return torch.cat((base, detail_packed), dim=1)


class BudgetedTaskScalableDecoder(nn.Module):
    """V4 synthesis transform for a global base plus sparse detail symbols."""

    def __init__(self, latent_channels: int = 128, detail_channels: int = 8):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        if detail_channels <= 0 or base_channels < 64:
            raise ValueError("invalid V4 latent/detail channel allocation")
        self.base_channels = base_channels
        self.detail_channels = int(detail_channels)

        self.base_up = UpsampleBlock(base_channels, 96)
        self.detail_projection = nn.Sequential(
            nn.Conv2d(detail_channels, 96, 3, padding=1),
            nn.GroupNorm(_groups(96), 96),
            nn.SiLU(inplace=True),
        )
        self.fusion = ResidualBlock(96)
        self.rate_modulation = RateConditionedAffine(96)
        self.up_h4 = UpsampleBlock(96, 64)
        self.up_h2 = UpsampleBlock(64, 40)
        self.up_h1 = UpsampleBlock(40, 24)
        self.head = nn.Conv2d(24, 3, 3, padding=1)

    def forward(
        self,
        latent: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = latent[:, :self.base_channels]
        detail_packed = latent[:, self.base_channels:]
        detail = F.pixel_shuffle(detail_packed, 2)
        features = self.fusion(
            self.base_up(base) + self.detail_projection(detail)
        )
        features = self.rate_modulation(features, rate_condition)
        features = self.up_h4(features)
        features = self.up_h2(features)
        features = self.up_h1(features)
        return self.head(features)


class ColorStableTaskScalableEncoder(nn.Module):
    """V5 analysis transform with explicit low-frequency chroma latents."""

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 8,
    ):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        structural_channels = base_channels - int(chroma_channels)
        if detail_channels <= 0 or chroma_channels <= 0 or structural_channels < 64:
            raise ValueError(
                "V5 requires positive detail/chroma channels and at least 64 "
                "structural base channels"
            )
        self.latent_channels = int(latent_channels)
        self.detail_channels = int(detail_channels)
        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels

        self.down1 = DownsampleBlock(3, 40)
        self.down2 = DownsampleBlock(40, 64)
        self.down3 = DownsampleBlock(64, 96)
        self.rate_modulation = RateConditionedAffine(96)
        self.structure_down = DownsampleBlock(96, structural_channels)
        self.detail_head = nn.Sequential(
            nn.Conv2d(96, detail_channels, 3, padding=1),
            nn.GroupNorm(_groups(detail_channels), detail_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(detail_channels),
        )
        # Deliberately omit normalization here: instance/group normalization
        # would remove the absolute Cb/Cr offset that carries global colour.
        self.chroma_analysis = nn.Sequential(
            nn.Conv2d(2, chroma_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(chroma_channels, chroma_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        detail_gate_h8: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self.down3(self.down2(self.down1(x)))
        features = self.rate_modulation(features, rate_condition)
        if detail_gate_h8.shape[-2:] != features.shape[-2:]:
            detail_gate_h8 = F.interpolate(
                detail_gate_h8, size=features.shape[-2:], mode="nearest"
            )
        detail = self.detail_head(features) * detail_gate_h8
        detail_packed = F.pixel_unshuffle(detail, 2)
        structure = self.structure_down(features)
        chroma_low = F.adaptive_avg_pool2d(x[:, 1:3], structure.shape[-2:])
        chroma = self.chroma_analysis(chroma_low)
        return torch.cat((structure, chroma, detail_packed), dim=1)


class ColorStableTaskScalableDecoder(nn.Module):
    """V5 synthesis transform with a direct chroma anchor reconstruction path."""

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 8,
    ):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        structural_channels = base_channels - int(chroma_channels)
        if detail_channels <= 0 or chroma_channels <= 0 or structural_channels < 64:
            raise ValueError("invalid V5 latent channel allocation")
        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels
        self.detail_channels = int(detail_channels)

        self.structure_up = UpsampleBlock(structural_channels, 96)
        self.chroma_up = UpsampleBlock(chroma_channels, 96)
        self.detail_projection = nn.Sequential(
            nn.Conv2d(detail_channels, 96, 3, padding=1),
            nn.GroupNorm(_groups(96), 96),
            nn.SiLU(inplace=True),
        )
        self.fusion = ResidualBlock(96)
        self.rate_modulation = RateConditionedAffine(96)
        self.up_h4 = UpsampleBlock(96, 64)
        self.up_h2 = UpsampleBlock(64, 40)
        self.up_h1 = UpsampleBlock(40, 24)
        self.luma_head = nn.Conv2d(24, 1, 3, padding=1)
        self.chroma_residual_head = nn.Conv2d(24, 2, 3, padding=1)
        self.chroma_anchor_head = nn.Conv2d(chroma_channels, 2, 1)

    def forward(
        self,
        latent: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        structure = latent[:, :self.structural_channels]
        chroma_start = self.structural_channels
        chroma_end = chroma_start + self.chroma_channels
        chroma = latent[:, chroma_start:chroma_end]
        detail = F.pixel_shuffle(latent[:, self.base_channels:], 2)
        features = self.fusion(
            self.structure_up(structure)
            + self.chroma_up(chroma)
            + self.detail_projection(detail)
        )
        features = self.rate_modulation(features, rate_condition)
        features = self.up_h4(features)
        features = self.up_h2(features)
        features = self.up_h1(features)
        luma = self.luma_head(features)
        chroma_anchor = F.interpolate(
            self.chroma_anchor_head(chroma),
            size=luma.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        chroma_output = self.chroma_residual_head(features) + chroma_anchor
        return torch.cat((luma, chroma_output), dim=1)
