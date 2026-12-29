"""Dense analysis and synthesis transforms for the V9 task hyperprior.

The transforms follow the scale-hyperprior design: four 5x5 stride-two
convolutions, full cross-channel GDN/IGDN, and a linear RGB synthesis head.
Task adaptation is deliberately kept out of the transform.  It is applied as
spatially varying quantization to the unified latent representation so the
hyperprior remains responsible for every reconstructed pixel.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .parameterization import NonnegativeParameterizer


def _inverse_softplus(value: torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse of softplus for positive initializers."""
    return value + torch.log(-torch.expm1(-value))


class GDN(nn.Module):
    """Generalized divisive normalization with a full channel interaction."""

    def __init__(
        self,
        channels: int,
        inverse: bool = False,
        beta_min: float = 1e-6,
        gamma_init: float = 0.1,
        parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.inverse = bool(inverse)
        self.beta_min = float(beta_min)
        self.parameterization = str(parameterization).lower()
        if self.parameterization not in {"softplus", "square"}:
            raise ValueError(
                "GDN parameterization must be 'softplus' or 'square'"
            )

        beta = torch.ones(self.channels)
        gamma = torch.full((self.channels, self.channels), 1e-6)
        gamma.diagonal().fill_(float(gamma_init))
        self._beta_parameterizer = NonnegativeParameterizer(self.beta_min)
        self._gamma_parameterizer = NonnegativeParameterizer(0.0)
        if self.parameterization == "square":
            beta_parameter = self._beta_parameterizer.init(beta)
            gamma_parameter = self._gamma_parameterizer.init(gamma)
        else:
            beta_parameter = _inverse_softplus(beta)
            gamma_parameter = _inverse_softplus(gamma)
        # Keep legacy state-dict names so architecture selection, rather than
        # tensor naming, controls how old checkpoints are interpreted.
        self.beta_reparam = nn.Parameter(beta_parameter)
        self.gamma_reparam = nn.Parameter(gamma_parameter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            if self.parameterization == "square":
                beta = self._beta_parameterizer(
                    self.beta_reparam.float()
                )
                gamma = self._gamma_parameterizer(
                    self.gamma_reparam.float()
                )
            else:
                beta = F.softplus(self.beta_reparam.float()) + self.beta_min
                gamma = F.softplus(self.gamma_reparam.float())
            gamma = gamma.reshape(
                self.channels, self.channels, 1, 1
            )
            norm = F.conv2d(x_float.square(), gamma, beta).clamp_min(
                self.beta_min
            ).sqrt()
            result = x_float * norm if self.inverse else x_float / norm
        return result


def _analysis_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=5, stride=2, padding=2
    )


def _synthesis_conv(in_channels: int, out_channels: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(
        in_channels,
        out_channels,
        kernel_size=5,
        stride=2,
        padding=2,
        output_padding=1,
    )


class TaskHyperpriorEncoder(nn.Module):
    """Dense H/16 analysis transform used by V9."""

    def __init__(
        self,
        latent_channels: int = 192,
        feature_channels: int = 128,
        gdn_parameterization: str = "softplus",
    ):
        super().__init__()
        n = int(feature_channels)
        m = int(latent_channels)
        self.layers = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, m),
        )
        self.base_channels = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TaskHyperpriorDecoder(nn.Module):
    """Dense H*16 synthesis transform with a linear RGB output head."""

    def __init__(
        self,
        latent_channels: int = 192,
        feature_channels: int = 128,
        gdn_parameterization: str = "softplus",
    ):
        super().__init__()
        n = int(feature_channels)
        m = int(latent_channels)
        self.layers = nn.Sequential(
            _synthesis_conv(m, n),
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

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.layers(y_hat)
