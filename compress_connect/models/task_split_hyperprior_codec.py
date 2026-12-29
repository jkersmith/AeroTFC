"""Task-scalable analysis and synthesis transforms for V10.

The base representation is dense at H/16.  A small task branch remains at
H/8 so sparse object evidence is not forced through the coarser base grid.
Pixel unshuffle packs that branch into the common H/16 entropy-coded tensor;
pixel shuffle restores it before synthesis.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


def packed_task_mask(
    task_mask_h8: torch.Tensor,
    task_channels_h8: int,
    target_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Expand an H/8 binary mask to packed task channels at H/16."""
    if task_mask_h8.dim() == 3:
        task_mask_h8 = task_mask_h8.unsqueeze(1)
    if task_mask_h8.dim() != 4 or task_mask_h8.shape[1] != 1:
        raise ValueError("task mask must have shape [B, 1, H/8, W/8]")
    if target_size is not None:
        expected = (2 * int(target_size[0]), 2 * int(target_size[1]))
        if task_mask_h8.shape[-2:] != expected:
            task_mask_h8 = F.interpolate(
                task_mask_h8.float(), size=expected, mode="nearest"
            )
    phase_mask = F.pixel_unshuffle(task_mask_h8.float(), 2) >= 0.5
    return phase_mask.repeat(1, int(task_channels_h8), 1, 1)


class TaskSplitHyperpriorEncoder(nn.Module):
    """Dense base plus sparse H/8 task analysis transform."""

    def __init__(
        self,
        base_channels: int = 128,
        task_channels_h8: int = 16,
        feature_channels: int = 128,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(task_channels_h8)
        self.packed_task_channels = 4 * self.task_channels_h8

        self.shared = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
        )
        self.base_head = _analysis_conv(n, self.base_channels)
        self.task_refine = nn.Sequential(
            nn.Conv2d(n, n, 5, padding=2, groups=n),
            nn.Conv2d(n, n, 1),
            nn.GELU(),
            nn.Conv2d(n, self.task_channels_h8, 3, padding=1),
        )
        # Used only by the training objective; it is not required by decoding.
        self.task_aux_head = nn.Conv2d(self.task_channels_h8, 1, 1)

    @property
    def latent_channels(self) -> int:
        return self.base_channels + self.packed_task_channels

    def forward(
        self,
        x: torch.Tensor,
        task_gate_h8: torch.Tensor,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features_h8 = self.shared(x)
        gate = F.interpolate(
            task_gate_h8.float(), size=features_h8.shape[-2:], mode="nearest"
        )
        base = self.base_head(features_h8)
        task = self.task_refine(features_h8) * gate
        task_aux = torch.sigmoid(self.task_aux_head(task)) if compute_aux else None
        packed_task = F.pixel_unshuffle(task, 2)
        return torch.cat((base, packed_task), dim=1), task_aux


class TaskSplitHyperpriorDecoder(nn.Module):
    """Fuse the H/16 base and unpacked H/8 task representation."""

    def __init__(
        self,
        base_channels: int = 128,
        task_channels_h8: int = 16,
        feature_channels: int = 128,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(task_channels_h8)
        self.base_up = nn.Sequential(
            _synthesis_conv(self.base_channels, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
        )
        self.task_fusion = nn.Sequential(
            nn.Conv2d(n + self.task_channels_h8, n, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(n, n, 3, padding=1),
        )
        self.synthesis = nn.Sequential(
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

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base = y_hat[:, :self.base_channels]
        packed_task = y_hat[:, self.base_channels:]
        expected = 4 * self.task_channels_h8
        if packed_task.shape[1] != expected:
            raise ValueError(
                f"expected {expected} packed task channels, got "
                f"{packed_task.shape[1]}"
            )
        base_h8 = self.base_up(base)
        task_h8 = F.pixel_shuffle(packed_task, 2)
        fused = base_h8 + self.task_fusion(torch.cat((base_h8, task_h8), dim=1))
        return self.synthesis(fused)
