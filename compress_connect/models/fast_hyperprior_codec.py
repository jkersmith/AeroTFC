"""Fast V8 analysis/synthesis transforms for task-preserving compression.

The base latent is a conventional, entropy-coded image representation.  A
small independently removable task residual is conditioned by the global
saliency allocation.  Removing that residual therefore never invalidates the
base reconstruction.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupGDN(nn.Module):
    """Low-cost grouped generalized divisive normalization.

    Standard dense GDN mixes every channel at every spatial position.  This
    variant retains cross-channel energy normalization inside small groups,
    while using only O(C) parameters and reductions.
    """

    def __init__(self, channels: int, group_size: int = 8, inverse: bool = False):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive")
        self.channels = int(channels)
        self.groups = max(1, (self.channels + group_size - 1) // group_size)
        self.padded_channels = self.groups * group_size
        self.group_size = int(group_size)
        self.inverse = bool(inverse)
        self.beta_raw = nn.Parameter(torch.full((channels,), 0.5))
        self.self_gamma_raw = nn.Parameter(torch.full((channels,), -2.0))
        self.group_gamma_raw = nn.Parameter(torch.full((channels,), -2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.channels:
            raise ValueError(
                f"expected {self.channels} channels, got {x.shape[1]}"
            )
        squared = x.float().square()
        if self.padded_channels != self.channels:
            squared = F.pad(
                squared, (0, 0, 0, 0, 0, self.padded_channels - self.channels)
            )
        grouped = squared.reshape(
            x.shape[0], self.groups, self.group_size, *x.shape[-2:]
        ).mean(dim=2, keepdim=True)
        grouped = grouped.expand(-1, -1, self.group_size, -1, -1).reshape(
            x.shape[0], self.padded_channels, *x.shape[-2:]
        )[:, :self.channels]
        beta = F.softplus(self.beta_raw).view(1, -1, 1, 1) + 1e-4
        self_gamma = F.softplus(self.self_gamma_raw).view(1, -1, 1, 1)
        group_gamma = F.softplus(self.group_gamma_raw).view(1, -1, 1, 1)
        norm = torch.sqrt(beta + self_gamma * x.float().square() + group_gamma * grouped)
        result = x.float() * norm if self.inverse else x.float() / norm
        return result.to(dtype=x.dtype)


class ResidualMixBlock(nn.Module):
    """Cheap channel mixer used after each sampling operation."""

    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        hidden = channels * expansion
        self.expand = nn.Conv2d(channels, hidden, 1, bias=False)
        self.depthwise = nn.Conv2d(
            hidden, hidden, 3, padding=1, groups=hidden, bias=False
        )
        self.project = nn.Conv2d(hidden, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.project(self.depthwise(F.silu(self.expand(x))))
        return x + residual


class AnalysisDownsample(nn.Module):
    """Depthwise-separable stride-2 analysis stage with grouped GDN."""

    def __init__(self, in_channels: int, out_channels: int, normalize: bool = True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 5, stride=2, padding=2,
            groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = GroupGDN(out_channels) if normalize else nn.Identity()
        self.refine = ResidualMixBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.norm(self.pointwise(self.depthwise(x))))


class BaseAnalysisHead(nn.Module):
    """Higher-capacity final analysis projection at the cheap H/16 scale."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.projection = nn.Conv2d(
            in_channels, out_channels, 5, stride=2, padding=2
        )
        self.refine = ResidualMixBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.refine(self.projection(x))


class SynthesisUpsample(nn.Module):
    """Resize-convolution synthesis stage without checkerboard upsampling."""

    def __init__(self, in_channels: int, out_channels: int, normalize: bool = True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 5, padding=2, groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = (
            GroupGDN(out_channels, inverse=True) if normalize else nn.Identity()
        )
        self.refine = ResidualMixBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.refine(self.norm(self.pointwise(self.depthwise(x))))


class ReceiverResidualBlock(nn.Module):
    """Receiver-side spatial refinement used only at low resolutions."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(F.silu(x))


class FastHyperpriorEncoder(nn.Module):
    """Single-trunk RGB analysis transform plus sparse task residual head."""

    def __init__(self, latent_channels: int = 160, detail_channels: int = 16):
        super().__init__()
        if not 0 < detail_channels < latent_channels:
            raise ValueError("detail_channels must split the latent tensor")
        self.base_channels = int(latent_channels - detail_channels)
        self.detail_channels = int(detail_channels)
        self.chroma_channels = 0

        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, 5, stride=2, padding=2),
            GroupGDN(48),
        )
        self.down2 = AnalysisDownsample(48, 72)
        self.down3 = AnalysisDownsample(72, 112)
        self.base_head = BaseAnalysisHead(112, self.base_channels)
        self.detail_head = AnalysisDownsample(
            112, self.detail_channels, normalize=False
        )

    def forward(
        self,
        x: torch.Tensor,
        detail_gate: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del rate_condition
        x = self.stem(x)
        x = self.down2(x)
        features_h8 = self.down3(x)
        base = self.base_head(features_h8)
        if detail_gate.shape[-2:] != features_h8.shape[-2:]:
            detail_gate = F.interpolate(
                detail_gate.float(), size=features_h8.shape[-2:], mode="nearest"
            ).to(dtype=features_h8.dtype)
        detail = self.detail_head(features_h8 * detail_gate)
        latent_gate = F.adaptive_max_pool2d(
            detail_gate.float(), detail.shape[-2:]
        ).to(dtype=detail.dtype)
        detail = detail * latent_gate
        return torch.cat((base, detail), dim=1)


class FastHyperpriorDecoder(nn.Module):
    """Asymmetric base decoder with an explicitly additive task residual."""

    def __init__(self, latent_channels: int = 160, detail_channels: int = 16):
        super().__init__()
        if not 0 < detail_channels < latent_channels:
            raise ValueError("detail_channels must split the latent tensor")
        self.base_channels = int(latent_channels - detail_channels)
        self.detail_channels = int(detail_channels)

        self.base_up1 = SynthesisUpsample(self.base_channels, 112)
        self.base_refine_latent = ReceiverResidualBlock(self.base_channels)
        self.base_refine_h8 = ReceiverResidualBlock(112)
        self.base_up2 = SynthesisUpsample(112, 72)
        self.base_up3 = SynthesisUpsample(72, 48)
        self.base_up4 = SynthesisUpsample(48, 32)
        self.base_rgb = nn.Conv2d(32, 3, 3, padding=1)

        # No bias is used in this path: a missing task stream produces an
        # exactly zero residual and therefore leaves the base image unchanged.
        self.detail_up1 = SynthesisUpsample(self.detail_channels, 24)
        self.detail_up2 = SynthesisUpsample(24, 20)
        self.detail_up3 = SynthesisUpsample(20, 16)
        self.detail_up4 = SynthesisUpsample(16, 12, normalize=False)
        self.detail_rgb = nn.Conv2d(12, 3, 3, padding=1, bias=False)
        self.detail_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        y: torch.Tensor,
        rate_condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del rate_condition
        base = y[:, :self.base_channels]
        detail = y[:, self.base_channels:]
        base = self.base_refine_latent(base)
        base = self.base_refine_h8(self.base_up1(base))
        base = self.base_up4(self.base_up3(self.base_up2(base)))
        base_logits = self.base_rgb(base)
        detail = self.detail_up4(
            self.detail_up3(self.detail_up2(self.detail_up1(detail)))
        )
        residual = self.detail_rgb(detail)
        return base_logits + self.detail_scale.clamp(0.0, 1.0) * residual
