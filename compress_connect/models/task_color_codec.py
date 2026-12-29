"""Task-conditioned color-preserving transforms for the V6 codec."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_scalable_codec import (
    DownsampleBlock,
    RateConditionedAffine,
    ResidualBlock,
    UpsampleBlock,
    _groups,
)


class TaskColorScalableEncoder(nn.Module):
    """Encode structure, a chroma anchor, and sparse structure/chroma detail.

    The output layout remains compatible with the existing sparse rANS stream:
    [H/16 structure, H/16 chroma anchor, packed H/8 sparse detail].
    """

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 4,
        chroma_detail_channels: int = 2,
    ):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        structural_channels = base_channels - int(chroma_channels)
        structure_detail_channels = int(detail_channels) - int(chroma_detail_channels)
        if (
            detail_channels <= 1
            or chroma_channels <= 0
            or chroma_detail_channels <= 0
            or structure_detail_channels <= 0
            or structural_channels < 64
        ):
            raise ValueError(
                "V6 requires positive structure/chroma detail allocations and "
                "at least 64 structural base channels"
            )
        self.latent_channels = int(latent_channels)
        self.detail_channels = int(detail_channels)
        self.chroma_detail_channels = int(chroma_detail_channels)
        self.structure_detail_channels = structure_detail_channels
        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels

        self.down1 = DownsampleBlock(3, 40)
        self.down2 = DownsampleBlock(40, 64)
        self.down3 = DownsampleBlock(64, 96)
        self.rate_modulation = RateConditionedAffine(96)
        self.structure_down = DownsampleBlock(96, structural_channels)
        self.structure_detail_head = nn.Sequential(
            nn.Conv2d(96, structure_detail_channels, 3, padding=1),
            nn.GroupNorm(_groups(structure_detail_channels), structure_detail_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(structure_detail_channels),
        )
        # Normalization would erase absolute Cb/Cr offsets in this path.
        self.chroma_detail_analysis = nn.Sequential(
            nn.Conv2d(2, 12, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, self.chroma_detail_channels, 3, padding=1),
        )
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

        structure_detail = self.structure_detail_head(features)
        chroma_h8 = F.adaptive_avg_pool2d(x[:, 1:3], features.shape[-2:])
        chroma_h16 = F.adaptive_avg_pool2d(
            x[:, 1:3],
            (max(1, features.shape[-2] // 2), max(1, features.shape[-1] // 2)),
        )
        chroma_low_h8 = F.interpolate(
            chroma_h16,
            size=features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        chroma_detail = self.chroma_detail_analysis(chroma_h8 - chroma_low_h8)
        detail = torch.cat((structure_detail, chroma_detail), dim=1)
        detail_packed = F.pixel_unshuffle(detail * detail_gate_h8, 2)

        structure = self.structure_down(features)
        chroma_low = F.adaptive_avg_pool2d(x[:, 1:3], structure.shape[-2:])
        chroma = self.chroma_analysis(chroma_low)
        return torch.cat((structure, chroma, detail_packed), dim=1)


class TaskColorScalableDecoder(nn.Module):
    """Decode V6 latents with a direct sparse chroma-residual output path."""

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 4,
        chroma_detail_channels: int = 2,
    ):
        super().__init__()
        packed_detail_channels = 4 * int(detail_channels)
        base_channels = int(latent_channels) - packed_detail_channels
        structural_channels = base_channels - int(chroma_channels)
        structure_detail_channels = int(detail_channels) - int(chroma_detail_channels)
        if (
            detail_channels <= 1
            or chroma_channels <= 0
            or chroma_detail_channels <= 0
            or structure_detail_channels <= 0
            or structural_channels < 64
        ):
            raise ValueError("invalid V6 latent channel allocation")
        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels
        self.detail_channels = int(detail_channels)
        self.chroma_detail_channels = int(chroma_detail_channels)
        self.structure_detail_channels = structure_detail_channels

        self.structure_up = UpsampleBlock(structural_channels, 96)
        self.chroma_up = UpsampleBlock(chroma_channels, 96)
        self.structure_detail_projection = nn.Sequential(
            nn.Conv2d(structure_detail_channels, 96, 3, padding=1),
            nn.GroupNorm(_groups(96), 96),
            nn.SiLU(inplace=True),
        )
        self.chroma_detail_projection = nn.Sequential(
            nn.Conv2d(chroma_detail_channels, 96, 3, padding=1),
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
        self.chroma_detail_head = nn.Sequential(
            nn.Conv2d(chroma_detail_channels, 12, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(12, 2, 3, padding=1),
        )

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
        structure_detail = detail[:, :self.structure_detail_channels]
        chroma_detail = detail[:, self.structure_detail_channels:]

        features = self.fusion(
            self.structure_up(structure)
            + self.chroma_up(chroma)
            + self.structure_detail_projection(structure_detail)
            + self.chroma_detail_projection(chroma_detail)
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
        chroma_sparse = F.interpolate(
            self.chroma_detail_head(chroma_detail),
            size=luma.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        chroma_output = (
            self.chroma_residual_head(features) + chroma_anchor + chroma_sparse
        )
        return torch.cat((luma, chroma_output), dim=1)


class BlurDownsample(nn.Module):
    """Fixed low-pass filtering before stride-two decimation."""

    def __init__(self, channels: int):
        super().__init__()
        kernel_1d = torch.tensor([1.0, 3.0, 3.0, 1.0])
        kernel = kernel_1d[:, None] * kernel_1d[None, :]
        kernel = kernel / kernel.sum()
        self.register_buffer(
            "kernel", kernel.view(1, 1, 4, 4).repeat(channels, 1, 1, 1)
        )
        self.channels = int(channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.conv2d(
            features,
            self.kernel.to(dtype=features.dtype),
            stride=2,
            padding=1,
            groups=self.channels,
        )


class LearnedAntialiasedDownsample(nn.Module):
    """Project H/8 evidence and low-pass it into an H/16 latent layer."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(out_channels),
        )
        self.downsample = BlurDownsample(out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.projection(features))


class ResizeConvolutionBlock(nn.Module):
    """Artifact-resistant two-times upsampling without sub-pixel shuffling."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
            ResidualBlock(out_channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.interpolate(
            features, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        return self.projection(features)


class TaskPreservingEncoder(nn.Module):
    """V7 analysis transform with a base layer and learned sparse enhancement.

    Unlike V6, the enhancement channels do not encode fixed 2x2 sub-pixel
    phases. This removes the phase dependence that produced grid-shaped damage
    around enhancement-cell boundaries.
    """

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 4,
        chroma_detail_channels: int = 2,
    ):
        super().__init__()
        enhancement_channels = 4 * int(detail_channels)
        chroma_enhancement_channels = 4 * int(chroma_detail_channels)
        structure_enhancement_channels = (
            enhancement_channels - chroma_enhancement_channels
        )
        base_channels = int(latent_channels) - enhancement_channels
        structural_channels = base_channels - int(chroma_channels)
        if (
            detail_channels <= 1
            or chroma_channels <= 0
            or chroma_detail_channels <= 0
            or structure_enhancement_channels <= 0
            or structural_channels < 64
        ):
            raise ValueError("invalid V7 latent channel allocation")

        self.latent_channels = int(latent_channels)
        self.detail_channels = int(detail_channels)
        self.chroma_detail_channels = int(chroma_detail_channels)
        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels
        self.structure_enhancement_channels = structure_enhancement_channels
        self.chroma_enhancement_channels = chroma_enhancement_channels

        self.down1 = DownsampleBlock(3, 40)
        self.down2 = DownsampleBlock(40, 64)
        self.down3 = DownsampleBlock(64, 96)
        self.rate_modulation = RateConditionedAffine(96)
        self.structure_down = DownsampleBlock(96, structural_channels)
        self.structure_enhancement = LearnedAntialiasedDownsample(
            96, structure_enhancement_channels
        )
        self.chroma_enhancement = LearnedAntialiasedDownsample(
            2, chroma_enhancement_channels
        )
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

        chroma_h8 = F.adaptive_avg_pool2d(x[:, 1:3], features.shape[-2:])
        structure_enhancement = self.structure_enhancement(
            features * detail_gate_h8
        )
        chroma_enhancement = self.chroma_enhancement(
            chroma_h8 * detail_gate_h8
        )
        structure = self.structure_down(features)
        chroma_low = F.adaptive_avg_pool2d(x[:, 1:3], structure.shape[-2:])
        chroma = self.chroma_analysis(chroma_low)
        return torch.cat(
            (structure, chroma, structure_enhancement, chroma_enhancement),
            dim=1,
        )


class TaskPreservingDecoder(nn.Module):
    """V7 synthesis transform with independent base/enhancement paths."""

    def __init__(
        self,
        latent_channels: int = 128,
        detail_channels: int = 8,
        chroma_channels: int = 4,
        chroma_detail_channels: int = 2,
    ):
        super().__init__()
        enhancement_channels = 4 * int(detail_channels)
        chroma_enhancement_channels = 4 * int(chroma_detail_channels)
        structure_enhancement_channels = (
            enhancement_channels - chroma_enhancement_channels
        )
        base_channels = int(latent_channels) - enhancement_channels
        structural_channels = base_channels - int(chroma_channels)
        if structure_enhancement_channels <= 0 or structural_channels < 64:
            raise ValueError("invalid V7 latent channel allocation")

        self.base_channels = base_channels
        self.chroma_channels = int(chroma_channels)
        self.structural_channels = structural_channels
        self.structure_enhancement_channels = structure_enhancement_channels
        self.chroma_enhancement_channels = chroma_enhancement_channels

        self.structure_up = ResizeConvolutionBlock(structural_channels, 96)
        self.chroma_up = ResizeConvolutionBlock(chroma_channels, 96)
        self.structure_enhancement_up = ResizeConvolutionBlock(
            structure_enhancement_channels, 96
        )
        self.chroma_enhancement_up = ResizeConvolutionBlock(
            chroma_enhancement_channels, 96
        )
        self.fusion = ResidualBlock(96)
        self.rate_modulation = RateConditionedAffine(96)
        self.up_h4 = ResizeConvolutionBlock(96, 64)
        self.up_h2 = ResizeConvolutionBlock(64, 40)
        self.up_h1 = ResizeConvolutionBlock(40, 24)
        self.luma_head = nn.Conv2d(24, 1, 3, padding=1)
        self.chroma_residual_head = nn.Conv2d(24, 2, 3, padding=1)
        self.chroma_anchor_head = nn.Conv2d(chroma_channels, 2, 1)
        self.chroma_enhancement_head = nn.Sequential(
            nn.Conv2d(96, 24, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(24, 2, 3, padding=1),
        )

    def forward(
        self,
        latent: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        structure = latent[:, :self.structural_channels]
        chroma_start = self.structural_channels
        chroma_end = chroma_start + self.chroma_channels
        structure_detail_end = (
            self.base_channels + self.structure_enhancement_channels
        )
        chroma = latent[:, chroma_start:chroma_end]
        structure_enhancement = latent[
            :, self.base_channels:structure_detail_end
        ]
        chroma_enhancement = latent[:, structure_detail_end:]

        chroma_enhancement_h8 = self.chroma_enhancement_up(
            chroma_enhancement
        )
        features = self.fusion(
            self.structure_up(structure)
            + self.chroma_up(chroma)
            + self.structure_enhancement_up(structure_enhancement)
            + chroma_enhancement_h8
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
        chroma_sparse = F.interpolate(
            self.chroma_enhancement_head(chroma_enhancement_h8),
            size=luma.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        chroma_output = (
            self.chroma_residual_head(features) + chroma_anchor + chroma_sparse
        )
        return torch.cat((luma, chroma_output), dim=1)
