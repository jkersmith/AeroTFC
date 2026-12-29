"""Dense Hyperprior base layer with an independent sparse task residual.

V11 deliberately keeps the base analysis/synthesis path equivalent to the
four-stage transform used by the CompressAI scale-hyperprior family.  The
H/8 task representation is entropy coded alongside the base latent, but it
is decoded by a separate residual head.  Consequently, disabling or dropping
the task stream cannot change the base reconstruction path.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


class TaskResidualHyperpriorEncoder(nn.Module):
    """CompressAI-style dense base analysis plus a gated H/8 task branch."""

    def __init__(
        self,
        base_channels: int = 192,
        task_channels_h8: int = 16,
        feature_channels: int = 128,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(task_channels_h8)
        self.packed_task_channels = 4 * self.task_channels_h8

        # These four analysis stages match the bmshj2018 Hyperprior layout.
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
        return torch.cat((base, F.pixel_unshuffle(task, 2)), dim=1), task_aux


class TaskResidualHyperpriorDecoder(nn.Module):
    """Decode the dense base first, then add an independent task residual."""

    def __init__(
        self,
        base_channels: int = 192,
        task_channels_h8: int = 16,
        feature_channels: int = 128,
        residual_channels: int = 64,
        residual_gain_init: float = 0.1,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        r = int(residual_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(task_channels_h8)

        # Four synthesis stages mirror the dense base analysis transform.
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

        # Bias-free layers guarantee a zero residual for a zero task stream.
        self.task_synthesis = nn.Sequential(
            nn.Conv2d(self.task_channels_h8, r, 3, padding=1, bias=False),
            nn.GELU(),
            nn.ConvTranspose2d(r, r, 5, stride=2, padding=2,
                               output_padding=1, bias=False),
            nn.GELU(),
            nn.ConvTranspose2d(r, r // 2, 5, stride=2, padding=2,
                               output_padding=1, bias=False),
            nn.GELU(),
            nn.ConvTranspose2d(r // 2, 3, 5, stride=2, padding=2,
                               output_padding=1, bias=False),
        )
        self.task_residual_gain = nn.Parameter(
            torch.tensor(float(residual_gain_init))
        )

    def split_latent(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = y_hat[:, :self.base_channels]
        packed_task = y_hat[:, self.base_channels:]
        expected = 4 * self.task_channels_h8
        if packed_task.shape[1] != expected:
            raise ValueError(
                f"expected {expected} packed task channels, got "
                f"{packed_task.shape[1]}"
            )
        return base, packed_task

    def decode_base(self, y_hat: torch.Tensor) -> torch.Tensor:
        base = y_hat[:, :self.base_channels]
        return self.base_synthesis(base)

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base, packed_task = self.split_latent(y_hat)
        base_rgb = self.base_synthesis(base)
        task_h8 = F.pixel_shuffle(packed_task, 2)
        residual = self.task_synthesis(task_h8)
        return base_rgb + self.task_residual_gain * residual
