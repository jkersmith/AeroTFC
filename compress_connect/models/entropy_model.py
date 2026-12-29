"""Scale hyperprior entropy model with zero compressai dependency.

Training follows a standard scale-hyperprior likelihood objective. Inference
uses the project's self-contained byte-stream backends:

* hyper-latent z: uniform INT8 + zlib
* main latent y: uniform INT8 or saliency-guided hot INT8 / cold INT4

The non-uniform y stream is the implementation hook for the paper's
task-driven bit allocation before channel coding.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..compression.nonuniform_quantization import (
    NonUniformLatentCodec,
    NonUniformQuantizationConfig,
)
from ..compression.universal_dither import dithered_symbols
from .parameterization import lower_bound


def bounded_scale(
    values: torch.Tensor,
    minimum: float = 0.11,
    maximum: float = 64.0,
) -> torch.Tensor:
    """Bound Gaussian scales while retaining recovery gradients."""
    return lower_bound(values, minimum).clamp_max(float(maximum))


def ste_quantize(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator: additive noise in training, round in eval."""
    if x.requires_grad or (x.is_leaf and torch.is_grad_enabled()):
        return x + torch.empty_like(x).uniform_(-0.5, 0.5)
    return torch.round(x)


class FactorizedEntropyBottleneck(nn.Module):
    """Factorized prior entropy model for hyper-latent z.

    Parameters intentionally match the earlier implementation so existing
    checkpoints can still load the learned CDF MLP weights.
    """

    def __init__(self, channels: int = 64, filters=(3, 3, 3, 3)):
        super().__init__()
        self.channels = channels

        layer_sizes = [1] + list(filters) + [1]
        self.matrices = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.factors = nn.ParameterList()

        for i in range(len(layer_sizes) - 1):
            in_f, out_f = layer_sizes[i], layer_sizes[i + 1]
            m = torch.empty(in_f, out_f)
            nn.init.xavier_uniform_(m)
            self.matrices.append(nn.Parameter(m))
            b = torch.empty(out_f)
            nn.init.zeros_(b)
            self.biases.append(nn.Parameter(b))
            if i < len(layer_sizes) - 2:
                f = torch.empty(out_f)
                nn.init.zeros_(f)
                self.factors.append(nn.Parameter(f))

    def _cdf_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = inputs
        for i, matrix in enumerate(self.matrices):
            logits = torch.matmul(logits, F.softplus(matrix)) + self.biases[i]
            if i < len(self.factors):
                logits = logits + torch.tanh(self.factors[i]) * torch.tanh(logits)
        return logits

    def _likelihood(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_float = x.float()
            shape = x_float.shape
            flat = x_float.reshape(-1, 1)
            lo = self._cdf_logits(flat - 0.5)
            hi = self._cdf_logits(flat + 0.5)
            return (
                torch.sigmoid(hi) - torch.sigmoid(lo)
            ).reshape(shape).clamp(min=1e-9)

    def forward(
        self,
        x: torch.Tensor,
        noise_amplitude: float = 1.0,
        universal_dither: bool = False,
        dither_phases: int = 16,
        dither_seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and torch.is_grad_enabled():
            noise = torch.empty_like(x).uniform_(-0.5, 0.5)
            x_hat = x + noise * max(0.0, float(noise_amplitude))
        elif universal_dither:
            _, x_hat, _ = dithered_symbols(
                x.float(),
                torch.ones_like(x, dtype=torch.float32),
                phases=dither_phases,
                seed=dither_seed,
            )
        else:
            x_hat = torch.round(x)
        return x_hat, self._likelihood(x_hat)

    def update(self, force: bool = True) -> None:
        return None

    def loss(self) -> torch.Tensor:
        return torch.zeros(())


class ChannelwiseEntropyBottleneck(nn.Module):
    """Learned factorized CDF with independent parameters for every z channel.

    Earlier project versions shared one scalar CDF across all hyper-latent
    channels.  Hyperprior channels have different statistics, so V9 uses the
    channel-wise monotonic transforms used by learned image codecs.
    """

    def __init__(self, channels: int = 128, filters=(3, 3, 3, 3)):
        super().__init__()
        self.channels = int(channels)
        layer_sizes = [1, *map(int, filters), 1]
        self.matrices = nn.ParameterList()
        self.biases = nn.ParameterList()
        self.factors = nn.ParameterList()

        for index, (in_features, out_features) in enumerate(
            zip(layer_sizes[:-1], layer_sizes[1:])
        ):
            positive_weight = torch.full(
                (self.channels, out_features, in_features),
                1.0 / float(in_features),
            )
            raw_weight = positive_weight + torch.log(
                -torch.expm1(-positive_weight)
            )
            self.matrices.append(nn.Parameter(raw_weight))
            self.biases.append(nn.Parameter(
                torch.zeros(self.channels, 1, out_features)
            ))
            if index < len(layer_sizes) - 2:
                self.factors.append(nn.Parameter(
                    torch.zeros(self.channels, 1, out_features)
                ))

    def _channel_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        """Evaluate the monotonic CDF transform on `[C, K, 1]` samples."""
        if inputs.dim() != 3 or inputs.shape[0] != self.channels:
            raise ValueError(
                "channel-wise CDF input must have shape [channels, samples, 1]"
            )
        logits = inputs.float()
        for index, matrix in enumerate(self.matrices):
            logits = torch.einsum(
                "cki,coi->cko", logits, F.softplus(matrix.float())
            ) + self.biases[index].float()
            if index < len(self.factors):
                logits = logits + torch.tanh(
                    self.factors[index].float()
                ) * torch.tanh(logits)
        return logits

    def symbol_probabilities(self, values: torch.Tensor) -> torch.Tensor:
        """Return per-channel PMFs for a one-dimensional symbol grid."""
        values = values.float().reshape(1, -1, 1).expand(
            self.channels, -1, -1
        )
        lower_logits = self._channel_logits(values - 0.5)
        upper_logits = self._channel_logits(values + 0.5)
        lower = torch.sigmoid(lower_logits).squeeze(-1)
        upper = torch.sigmoid(upper_logits).squeeze(-1)
        probabilities = (upper - lower).clamp_min(0.0)
        probabilities = torch.cat(
            (
                probabilities[:, :1] + lower[:, :1],
                probabilities[:, 1:-1],
                probabilities[:, -1:] + (1.0 - upper[:, -1:]),
            ),
            dim=1,
        )
        return probabilities

    def quantized_symbol_probabilities(
        self,
        symbols: torch.Tensor,
        quant_steps: torch.Tensor,
        offset: float = 0.0,
        escape_tails: bool = False,
    ) -> torch.Tensor:
        """Return per-channel PMFs for integer symbols at arbitrary steps."""
        steps = quant_steps.float().reshape(self.channels, 1, 1)
        centers = (
            symbols.float().reshape(1, -1, 1) + float(offset)
        ) * steps
        lower = torch.sigmoid(self._channel_logits(centers - 0.5 * steps))
        upper = torch.sigmoid(self._channel_logits(centers + 0.5 * steps))
        probabilities = (upper - lower).clamp_min(0.0).squeeze(-1)
        lower_tail = lower[:, :1, :].squeeze(-1)
        upper_tail = 1.0 - upper[:, -1:, :].squeeze(-1)
        if escape_tails:
            return torch.cat(
                (probabilities, lower_tail + upper_tail), dim=1
            )
        return torch.cat(
            (
                probabilities[:, :1] + lower_tail,
                probabilities[:, 1:-1],
                probabilities[:, -1:] + upper_tail,
            ),
            dim=1,
        )

    def _likelihood(
        self,
        x: torch.Tensor,
        quant_steps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dim() != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"z must have shape [B, {self.channels}, H, W]"
            )
        with torch.autocast(device_type=x.device.type, enabled=False):
            b, _, h, w = x.shape
            values = x.float().permute(1, 0, 2, 3).reshape(
                self.channels, -1, 1
            )
            if quant_steps is None:
                half_steps = values.new_tensor(0.5)
            else:
                half_steps = 0.5 * quant_steps.float().reshape(
                    self.channels, 1, 1
                )
            lower = torch.sigmoid(self._channel_logits(values - half_steps))
            upper = torch.sigmoid(self._channel_logits(values + half_steps))
            likelihood = (upper - lower).clamp_min(1e-9)
            return likelihood.reshape(
                self.channels, b, h, w
            ).permute(1, 0, 2, 3).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        noise_amplitude: float = 1.0,
        ste_reconstruction: bool = False,
        universal_dither: bool = False,
        dither_phases: int = 16,
        dither_seed: int = 0,
        quant_steps: torch.Tensor | None = None,
        deployment_mix: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_steps = (
            x.new_ones((1, self.channels, 1, 1), dtype=torch.float32)
            if quant_steps is None
            else quant_steps.float().to(x.device)
        )
        steps = base_steps.expand_as(x)
        if self.training and torch.is_grad_enabled():
            noise = torch.empty_like(x).uniform_(-0.5, 0.5)
            likelihood_sample = (
                x + noise * steps * max(0.0, float(noise_amplitude))
            )
            if ste_reconstruction:
                if universal_dither:
                    _, deployment_value, _ = dithered_symbols(
                        x.float(),
                        steps,
                        phases=dither_phases,
                        seed=dither_seed,
                    )
                else:
                    deployment_value = torch.round(x / steps) * steps
                x_hat = x + (deployment_value - x).detach()
            else:
                mix = min(max(float(deployment_mix), 0.0), 1.0)
                if mix > 0.0:
                    deployment_value = torch.round(x / steps) * steps
                    deployment_ste = x + (deployment_value - x).detach()
                    x_hat = torch.lerp(likelihood_sample, deployment_ste, mix)
                else:
                    x_hat = likelihood_sample
        elif universal_dither:
            _, x_hat, _ = dithered_symbols(
                x.float(),
                steps,
                phases=dither_phases,
                seed=dither_seed,
            )
        else:
            x_hat = torch.round(x / steps) * steps
        likelihood_input = (
            likelihood_sample
            if self.training and torch.is_grad_enabled()
            else x_hat
        )
        return x_hat, self._likelihood(
            likelihood_input, quant_steps=base_steps
        )

    def update(self, force: bool = True) -> None:
        return None

    def loss(self) -> torch.Tensor:
        return next(self.parameters()).new_zeros(())


class GaussianEntropyModel(nn.Module):
    """Gaussian conditional p(y | z) for training and byte coding for inference."""

    def forward(
        self,
        y: torch.Tensor,
        scales: torch.Tensor,
        means: torch.Tensor | None = None,
        quant_steps: torch.Tensor | None = None,
        noise_amplitude: float = 1.0,
        ste_reconstruction: bool = False,
        universal_dither: bool = False,
        dither_phases: int = 16,
        dither_seed: int = 0,
        mean_centered_quantization: bool = False,
        deployment_mix: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=y.device.type, enabled=False):
            y_float = y.float()
            if means is None:
                means_float = torch.zeros_like(y_float)
            else:
                means_float = means.float()
            scales_float = lower_bound(scales.float().abs(), 1e-6)
            steps_float = (
                torch.ones_like(y_float)
                if quant_steps is None else quant_steps.float().expand_as(y_float)
            ).clamp_min(1e-6)
            if self.training and torch.is_grad_enabled():
                amplitude = max(0.0, float(noise_amplitude))
                noise = torch.empty_like(y_float).uniform_(-0.5, 0.5)
                likelihood_sample = (
                    y_float + noise * steps_float * amplitude
                )
                if ste_reconstruction:
                    residual = y_float - means_float
                    if universal_dither:
                        _, deployment_residual, _ = dithered_symbols(
                            residual if mean_centered_quantization else y_float,
                            steps_float,
                            phases=dither_phases,
                            seed=dither_seed,
                        )
                        deployment_value = (
                            means_float + deployment_residual
                            if mean_centered_quantization
                            else deployment_residual
                        )
                    else:
                        deployment_value = torch.round(
                            (
                                residual
                                if mean_centered_quantization else y_float
                            ) / steps_float
                        ) * steps_float
                        if mean_centered_quantization:
                            deployment_value = means_float + deployment_value
                    y_hat = y_float + (
                        deployment_value - y_float
                    ).detach()
                else:
                    mix = min(max(float(deployment_mix), 0.0), 1.0)
                    if mix > 0.0:
                        residual = y_float - means_float
                        deployment_value = torch.round(
                            (
                                residual
                                if mean_centered_quantization else y_float
                            ) / steps_float
                        ) * steps_float
                        if mean_centered_quantization:
                            deployment_value = means_float + deployment_value
                        deployment_ste = y_float + (
                            deployment_value - y_float
                        ).detach()
                        y_hat = torch.lerp(
                            likelihood_sample, deployment_ste, mix
                        )
                    else:
                        y_hat = likelihood_sample
            elif universal_dither:
                _, deployment_residual, _ = dithered_symbols(
                    (
                        y_float - means_float
                        if mean_centered_quantization else y_float
                    ),
                    steps_float,
                    phases=dither_phases,
                    seed=dither_seed,
                )
                y_hat = (
                    means_float + deployment_residual
                    if mean_centered_quantization else deployment_residual
                )
            else:
                quantization_input = (
                    y_float - means_float
                    if mean_centered_quantization else y_float
                )
                y_hat = torch.round(
                    quantization_input / steps_float
                ) * steps_float
                if mean_centered_quantization:
                    y_hat = means_float + y_hat
            half_step = steps_float * 0.5
            likelihood_input = (
                likelihood_sample
                if self.training and torch.is_grad_enabled()
                else y_hat
            )
            upper = (
                likelihood_input + half_step - means_float
            ) / scales_float
            lower = (
                likelihood_input - half_step - means_float
            ) / scales_float
            cdf_u = 0.5 * (1.0 + torch.erf(upper / math.sqrt(2.0)))
            cdf_l = 0.5 * (1.0 + torch.erf(lower / math.sqrt(2.0)))
            return y_hat, (cdf_u - cdf_l).clamp(min=1e-9)

    def compress(
        self,
        y: torch.Tensor,
        saliency: torch.Tensor | None = None,
        qconfig: NonUniformQuantizationConfig | None = None,
    ) -> list[bytes]:
        if saliency is not None:
            streams, _ = NonUniformLatentCodec.encode(y, saliency, qconfig)
            return streams
        y_quant = torch.round(y).clamp(-128, 127).to(torch.int8)
        return [zlib.compress(y_quant.cpu().numpy().tobytes(), level=6)]

    def decompress(
        self,
        streams: list[bytes],
        shape: tuple[int, int],
        channels: int,
        device: torch.device | str = "cpu",
        qconfig: NonUniformQuantizationConfig | None = None,
    ) -> torch.Tensor:
        latent_shape = (1, int(channels), int(shape[0]), int(shape[1]))
        if len(streams) == 3:
            return NonUniformLatentCodec.decode(
                streams, latent_shape, device=device, config=qconfig
            )
        return NonUniformLatentCodec.decode_uniform_int8(
            streams, latent_shape, device=device
        )


class HyperpriorEntropyModel(nn.Module):
    """Scale hyperprior used by SDRF-Net.

    y: [B, M, H/8, W/8]
    z: [B, N, H/64, W/64]
    """

    def __init__(
        self,
        M: int = 192,
        N: int = 64,
        qconfig: NonUniformQuantizationConfig | None = None,
        stable_parameters: bool = False,
    ):
        super().__init__()
        self.M = M
        self.N = N
        self.qconfig = qconfig or NonUniformQuantizationConfig()
        self.stable_parameters = bool(stable_parameters)

        self.hyper_encoder = nn.Sequential(
            nn.Conv2d(M, N, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(N, N, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(N, N, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.entropy_bottleneck = FactorizedEntropyBottleneck(N)

        self.hyper_decoder = nn.Sequential(
            nn.ConvTranspose2d(N, N, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(N, N, 3, stride=2, padding=1, output_padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ConvTranspose2d(N, 2 * M, 3, stride=2, padding=1, output_padding=1),
        )

        self.gaussian_conditional = GaussianEntropyModel()

    def hyper_analysis(self, y: torch.Tensor) -> torch.Tensor:
        """Run the V8 hyper-analysis in FP32 before its values can overflow."""
        if not self.stable_parameters:
            return self.hyper_encoder(y)
        with torch.autocast(device_type=y.device.type, enabled=False):
            return self.hyper_encoder(y.float()).clamp(-128.0, 127.0)

    def decode_parameters(
        self,
        z_hat: torch.Tensor,
        target_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate coder-aligned Gaussian parameters.

        V8 uses the same finite scale interval as the rANS scale table and
        bounds mean predictions before integer centering. Earlier
        architectures retain their checkpoint-compatible parameterization.
        """
        if self.stable_parameters:
            with torch.autocast(device_type=z_hat.device.type, enabled=False):
                params = self.hyper_decoder(z_hat.float())
                raw_scales, means = torch.chunk(params, 2, dim=1)
                scales = bounded_scale(raw_scales.abs())
                means = means.clamp(-128.0, 127.0)
        else:
            params = self.hyper_decoder(z_hat)
            scales, means = torch.chunk(params, 2, dim=1)
            scales = lower_bound(scales.abs(), 1e-6)
        if scales.shape[-2:] != target_size:
            scales = F.interpolate(scales, size=target_size, mode="nearest")
            means = F.interpolate(means, size=target_size, mode="nearest")
        return scales.float(), means.float()

    def forward(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.hyper_analysis(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales, means = self.decode_parameters(z_hat, y.shape[-2:])
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales, means)
        return y_hat, y_likelihoods, z_likelihoods

    def likelihoods_for_quantized(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        quant_steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate likelihoods for the exact variable-step inference bins."""
        z = self.hyper_analysis(y)
        z_rounded = torch.round(z)
        z_hat = z + (z_rounded - z).detach()
        z_likelihoods = self.entropy_bottleneck._likelihood(z_hat)
        scales, means = self.decode_parameters(z_hat, y.shape[-2:])
        with torch.autocast(device_type=y.device.type, enabled=False):
            scales_float = lower_bound(scales.float().abs(), 1e-6)
            means_float = means.float()
            y_hat_float = y_hat.float()
            half_step = quant_steps.float() * 0.5
            upper = (y_hat_float + half_step - means_float) / scales_float
            lower = (y_hat_float - half_step - means_float) / scales_float
            cdf_upper = 0.5 * (1.0 + torch.erf(upper / math.sqrt(2.0)))
            cdf_lower = 0.5 * (1.0 + torch.erf(lower / math.sqrt(2.0)))
            y_likelihoods = (cdf_upper - cdf_lower).clamp(min=1e-9)
        return y_likelihoods, z_likelihoods

    def compress(
        self,
        y: torch.Tensor,
        saliency: torch.Tensor | None = None,
    ) -> dict:
        z = self.hyper_analysis(y)
        z_bytes = zlib.compress(
            torch.round(z).clamp(-128, 127).to(torch.int8).cpu().numpy().tobytes(),
            level=6,
        )
        y_streams = self.gaussian_conditional.compress(
            y,
            saliency=saliency,
            qconfig=self.qconfig if saliency is not None else None,
        )
        return {
            "strings": [y_streams, [z_bytes]],
            "shape": tuple(int(v) for v in y.shape[-2:]),
            "codec": "nonuniform-int8-int4" if saliency is not None else "uniform-int8",
        }

    def decompress(self, strings: list[list[bytes]], shape: tuple[int, int]) -> torch.Tensor:
        y_strs, z_strs = strings[0], strings[1]
        h, w = int(shape[0]), int(shape[1])
        dev = next(self.parameters()).device

        z_h = (h + 7) // 8
        z_w = (w + 7) // 8
        z_raw = zlib.decompress(z_strs[0])
        _ = torch.from_numpy(np.frombuffer(z_raw, dtype=np.int8).copy()).reshape(
            1, self.N, z_h, z_w
        ).to(torch.float32).to(dev)

        return self.gaussian_conditional.decompress(
            y_strs, (h, w), self.M, device=dev, qconfig=self.qconfig
        )

    def update(self, force: bool = True) -> None:
        return None

    def aux_loss(self) -> torch.Tensor:
        return torch.zeros((), device=next(self.parameters()).device)

    @property
    def entropy_bottleneck_z(self) -> FactorizedEntropyBottleneck:
        """Alias for code that uses the explicit hyper-latent name."""
        return self.entropy_bottleneck


class TaskHyperpriorEntropyModel(nn.Module):
    """V9 hyperprior with H/64 z and channel-wise factorized entropy."""

    def __init__(
        self,
        M: int = 192,
        N: int = 128,
        qconfig: NonUniformQuantizationConfig | None = None,
        soft_quantizer: dict | None = None,
        predict_mean: bool = False,
    ) -> None:
        super().__init__()
        self.M = int(M)
        self.N = int(N)
        self.qconfig = qconfig or NonUniformQuantizationConfig(
            base_symbol_mode="entropy"
        )
        self.predict_mean = bool(predict_mean)
        quantizer = dict(soft_quantizer or {})
        self.soft_quantizer_enabled = bool(quantizer.get("enabled", False))
        self.ste_reconstruction = bool(
            quantizer.get("ste_reconstruction", False)
        )
        self.universal_dither_enabled = bool(
            quantizer.get("universal_dither", False)
        )
        self.mean_centered_quantization = bool(
            quantizer.get("mean_centered_quantization", False)
        )
        self.dither_phases = int(quantizer.get("dither_phases", 16))
        self.dither_seed = int(quantizer.get("dither_seed", 17))
        self.z_dither_seed = self.dither_seed + 104_729
        self.quant_step_min = float(quantizer.get("step_min", 0.0625))
        self.quant_step_max = float(quantizer.get("step_max", 2.0))
        step_init = float(quantizer.get("step_init", 0.125))
        if not 0.0 < self.quant_step_min < self.quant_step_max:
            raise ValueError("soft quantizer requires 0 < step_min < step_max")
        if not self.quant_step_min < step_init < self.quant_step_max:
            raise ValueError("soft quantizer step_init must lie inside its bounds")
        if self.universal_dither_enabled and not self.soft_quantizer_enabled:
            raise ValueError("universal dither requires the soft quantizer")
        if self.universal_dither_enabled and self.dither_phases < 2:
            raise ValueError("universal dither requires at least two phases")
        if self.soft_quantizer_enabled:
            fraction = (step_init - self.quant_step_min) / (
                self.quant_step_max - self.quant_step_min
            )
            raw = math.log(fraction / (1.0 - fraction))
            self.channel_step_logits = nn.Parameter(
                torch.full((1, self.M, 1, 1), raw)
            )
        else:
            self.register_parameter("channel_step_logits", None)
        self.z_soft_quantizer_enabled = bool(
            self.soft_quantizer_enabled and "z_step_init" in quantizer
        )
        self.z_quant_step_min = float(quantizer.get("z_step_min", 1.0))
        self.z_quant_step_max = float(quantizer.get("z_step_max", 1.0))
        if self.z_soft_quantizer_enabled:
            z_step_init = float(quantizer["z_step_init"])
            if not 0.0 < self.z_quant_step_min < self.z_quant_step_max:
                raise ValueError(
                    "z soft quantizer requires 0 < z_step_min < z_step_max"
                )
            if not self.z_quant_step_min < z_step_init < self.z_quant_step_max:
                raise ValueError(
                    "z soft quantizer step_init must lie inside its bounds"
                )
            fraction = (z_step_init - self.z_quant_step_min) / (
                self.z_quant_step_max - self.z_quant_step_min
            )
            raw = math.log(fraction / (1.0 - fraction))
            self.z_channel_step_logits = nn.Parameter(
                torch.full((1, self.N, 1, 1), raw)
            )
        else:
            self.register_parameter("z_channel_step_logits", None)
        self.register_buffer(
            "noise_amplitude",
            torch.tensor(1.0, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "deployment_mix",
            torch.tensor(0.0, dtype=torch.float32),
            persistent=False,
        )

        self.hyper_encoder = nn.Sequential(
            nn.Conv2d(self.M, self.N, 3, stride=1, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(self.N, self.N, 5, stride=2, padding=2),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(self.N, self.N, 5, stride=2, padding=2),
        )
        self.entropy_bottleneck = ChannelwiseEntropyBottleneck(self.N)
        self.hyper_decoder = nn.Sequential(
            nn.ConvTranspose2d(
                self.N, self.N, 5, stride=2, padding=2, output_padding=1
            ),
            nn.LeakyReLU(inplace=True),
            nn.ConvTranspose2d(
                self.N, self.N, 5, stride=2, padding=2, output_padding=1
            ),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(self.N, self.M, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        if self.predict_mean:
            self.hyper_mean_head = nn.Conv2d(
                self.N, self.M, 3, stride=1, padding=1
            )
            nn.init.zeros_(self.hyper_mean_head.weight)
            nn.init.zeros_(self.hyper_mean_head.bias)
        else:
            self.hyper_mean_head = None
        self.gaussian_conditional = GaussianEntropyModel()

    def hyper_analysis(self, y: torch.Tensor) -> torch.Tensor:
        """Analyze magnitudes for scale-only or signed values for mean-scale."""
        with torch.autocast(device_type=y.device.type, enabled=False):
            values = y.float() if self.predict_mean else y.float().abs()
            return self.hyper_encoder(values)

    def decode_parameters(
        self,
        z_hat: torch.Tensor,
        target_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.autocast(device_type=z_hat.device.type, enabled=False):
            features = self.hyper_decoder[0](z_hat.float())
            features = self.hyper_decoder[1](features)
            features = self.hyper_decoder[2](features)
            features = self.hyper_decoder[3](features)
            scales = self.hyper_decoder[4](features)
            scales = bounded_scale(self.hyper_decoder[5](scales))
            means = (
                self.hyper_mean_head(features).clamp(-128.0, 127.0)
                if self.hyper_mean_head is not None
                else torch.zeros_like(scales)
            )
            if scales.shape[-2:] != target_size:
                scales = F.interpolate(scales, size=target_size, mode="nearest")
                means = F.interpolate(means, size=target_size, mode="nearest")
        return scales.float(), means.float()

    def channel_quant_steps(self) -> torch.Tensor:
        """Return bounded learned per-channel deployment step sizes."""
        if self.channel_step_logits is None:
            return next(self.parameters()).new_ones((1, self.M, 1, 1))
        fraction = torch.sigmoid(self.channel_step_logits.float())
        return self.quant_step_min + (
            self.quant_step_max - self.quant_step_min
        ) * fraction

    def effective_quant_steps(
        self, spatial_steps: torch.Tensor | None = None
    ) -> torch.Tensor:
        channel_steps = self.channel_quant_steps()
        if spatial_steps is None:
            return channel_steps
        return channel_steps * spatial_steps.float()

    def z_quant_steps(self) -> torch.Tensor:
        """Return bounded per-channel hyper-latent quantization steps."""
        if self.z_channel_step_logits is None:
            return next(self.parameters()).new_ones((1, self.N, 1, 1))
        fraction = torch.sigmoid(self.z_channel_step_logits.float())
        return self.z_quant_step_min + (
            self.z_quant_step_max - self.z_quant_step_min
        ) * fraction

    def set_noise_amplitude(self, value: float) -> None:
        if value < 0.0:
            raise ValueError("noise amplitude must be non-negative")
        self.noise_amplitude.fill_(float(value))

    def set_deployment_mix(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("deployment mix must be in [0, 1]")
        self.deployment_mix.fill_(float(value))

    def quantize_y(
        self,
        y: torch.Tensor,
        spatial_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply soft training noise or deployment universal quantization."""
        steps = self.effective_quant_steps(spatial_steps).to(y.device)
        if self.training and torch.is_grad_enabled():
            if self.ste_reconstruction:
                if self.universal_dither_enabled:
                    _, deployment_value, _ = dithered_symbols(
                        y.float(),
                        steps,
                        phases=self.dither_phases,
                        seed=self.dither_seed,
                    )
                else:
                    deployment_value = torch.round(y / steps) * steps
                y_hat = y + (deployment_value - y).detach()
            else:
                noise = torch.empty_like(y).uniform_(-0.5, 0.5)
                noisy_value = (
                    y + noise * steps * float(self.noise_amplitude.item())
                )
                mix = float(self.deployment_mix.item())
                if mix > 0.0:
                    deployment_value = torch.round(y / steps) * steps
                    deployment_ste = y + (deployment_value - y).detach()
                    y_hat = torch.lerp(noisy_value, deployment_ste, mix)
                else:
                    y_hat = noisy_value
        elif self.universal_dither_enabled:
            _, y_hat, _ = dithered_symbols(
                y.float(),
                steps,
                phases=self.dither_phases,
                seed=self.dither_seed,
            )
        else:
            y_hat = torch.round(y / steps) * steps
        return y_hat, steps

    def quantize_y_conditioned(
        self,
        y: torch.Tensor,
        spatial_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize y on the same conditional-mean lattice as deployment.

        Legacy checkpoints retain the absolute lattice. New checkpoints can
        opt into residual symbols around the hyperprior mean, which keeps the
        training reconstruction, rate estimate, encoder and decoder aligned
        when the external quantization profile changes.
        """
        if not self.mean_centered_quantization:
            return self.quantize_y(y, spatial_steps)
        steps = self.effective_quant_steps(spatial_steps).to(y.device)
        z = self.hyper_analysis(y)
        z_steps = self.z_quant_steps().to(y.device)
        if self.universal_dither_enabled:
            _, z_deployment, _ = dithered_symbols(
                z.float(),
                z_steps.expand_as(z),
                phases=self.dither_phases,
                seed=self.z_dither_seed,
            )
        else:
            z_deployment = torch.round(z / z_steps) * z_steps
        if self.training and torch.is_grad_enabled():
            z_deployment_ste = z + (z_deployment - z).detach()
            if self.ste_reconstruction:
                z_hat = z_deployment_ste
            else:
                z_noise = torch.empty_like(z).uniform_(-0.5, 0.5)
                z_noisy = z + z_noise * z_steps * float(
                    self.noise_amplitude.item()
                )
                z_hat = torch.lerp(
                    z_noisy,
                    z_deployment_ste,
                    float(self.deployment_mix.item()),
                )
        else:
            z_hat = z_deployment
        _, means = self.decode_parameters(z_hat, y.shape[-2:])
        residual = y.float() - means
        if self.training and torch.is_grad_enabled() and not self.ste_reconstruction:
            noise = torch.empty_like(residual).uniform_(-0.5, 0.5)
            noisy_value = y.float() + noise * steps * float(
                self.noise_amplitude.item()
            )
            mix = float(self.deployment_mix.item())
            if mix > 0.0:
                deployment_residual = torch.round(residual / steps) * steps
                deployment_value = means + deployment_residual
                deployment_ste = y.float() + (
                    deployment_value - y.float()
                ).detach()
                y_hat = torch.lerp(noisy_value, deployment_ste, mix)
            else:
                y_hat = noisy_value
        else:
            if self.universal_dither_enabled:
                _, residual_hat, _ = dithered_symbols(
                    residual,
                    steps,
                    phases=self.dither_phases,
                    seed=self.dither_seed,
                )
            else:
                residual_hat = torch.round(residual / steps) * steps
            deployment_value = means + residual_hat
            y_hat = (
                y.float() + (deployment_value - y.float()).detach()
                if self.training and torch.is_grad_enabled()
                else deployment_value
            )
        return y_hat.to(dtype=y.dtype), steps

    def forward(
        self, y: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.hyper_analysis(y)
        z_steps = self.z_quant_steps().to(y.device)
        z_hat, z_likelihoods = self.entropy_bottleneck(
            z,
            noise_amplitude=float(self.noise_amplitude.item()),
            ste_reconstruction=self.ste_reconstruction,
            universal_dither=self.universal_dither_enabled,
            dither_phases=self.dither_phases,
            dither_seed=self.z_dither_seed,
            quant_steps=z_steps,
            deployment_mix=float(self.deployment_mix.item()),
        )
        scales, means = self.decode_parameters(z_hat, y.shape[-2:])
        steps = self.effective_quant_steps().to(y.device)
        y_hat, y_likelihoods = self.gaussian_conditional(
            y,
            scales,
            means,
            quant_steps=steps,
            noise_amplitude=float(self.noise_amplitude.item()),
            ste_reconstruction=self.ste_reconstruction,
            universal_dither=self.universal_dither_enabled,
            dither_phases=self.dither_phases,
            dither_seed=self.dither_seed,
            mean_centered_quantization=self.mean_centered_quantization,
            deployment_mix=float(self.deployment_mix.item()),
        )
        return y_hat, y_likelihoods, z_likelihoods

    def likelihoods_for_quantized(
        self,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        quant_steps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate probabilities at the exact deployment reconstruction.

        This path must be deterministic even while the module is in training
        mode.  It is used to align the forward value of the differentiable
        rate objective with the symbols that rANS will actually encode.
        """
        z = self.hyper_analysis(y)
        z_steps = self.z_quant_steps().to(y.device)
        if self.universal_dither_enabled:
            _, z_deployment, _ = dithered_symbols(
                z.float(),
                z_steps.expand_as(z),
                phases=self.dither_phases,
                seed=self.z_dither_seed,
            )
        else:
            z_deployment = torch.round(z / z_steps) * z_steps
        z_hat = z + (z_deployment - z).detach()
        z_likelihoods = self.entropy_bottleneck._likelihood(
            z_hat, quant_steps=z_steps
        )
        scales, means = self.decode_parameters(z_hat, y.shape[-2:])
        with torch.autocast(device_type=y.device.type, enabled=False):
            half_step = quant_steps.float() * 0.5
            upper = (y_hat.float() + half_step - means) / scales
            lower = (y_hat.float() - half_step - means) / scales
            sqrt_two = math.sqrt(2.0)
            y_likelihoods = (
                0.5 * (torch.erf(upper / sqrt_two) - torch.erf(lower / sqrt_two))
            ).clamp_min(1e-9)
        return y_likelihoods, z_likelihoods

    def update(self, force: bool = True) -> None:
        return None

    def aux_loss(self) -> torch.Tensor:
        return next(self.parameters()).new_zeros(())

    @property
    def entropy_bottleneck_z(self) -> ChannelwiseEntropyBottleneck:
        return self.entropy_bottleneck


class ScaleGroupedSemanticHyperpriorEntropyModel(
    TaskHyperpriorEntropyModel
):
    """One Hyperprior with scale-specific semantic quantization and priors.

    P3, P4 and P5 remain in one entropy stream.  The hyper-analysis and
    hyper-synthesis trunk are shared, while each packed scale group receives a
    bounded quantization multiplier and an affine calibration of its Gaussian
    scale/mean parameters.  All parameters are used by both differentiable
    rate estimation and the deployment rANS codec.
    """

    group_names = ("p3", "p4", "p5")

    def __init__(
        self,
        M: int,
        N: int,
        group_channels: Sequence[int],
        qconfig: NonUniformQuantizationConfig | None = None,
        soft_quantizer: dict | None = None,
        predict_mean: bool = True,
        group_config: dict | None = None,
    ) -> None:
        super().__init__(
            M=M,
            N=N,
            qconfig=qconfig,
            soft_quantizer=soft_quantizer,
            predict_mean=predict_mean,
        )
        self.group_channels = tuple(int(value) for value in group_channels)
        if len(self.group_channels) != len(self.group_names):
            raise ValueError("semantic entropy groups must contain P3/P4/P5")
        if min(self.group_channels) <= 0 or sum(self.group_channels) != self.M:
            raise ValueError(
                "semantic entropy group channels must be positive and sum to M"
            )

        config = dict(group_config or {})
        quantization = dict(config.get("quantization", {}))
        probability = dict(config.get("probability", {}))
        self.group_step_min = float(
            quantization.get("min_multiplier", 0.5)
        )
        self.group_step_max = float(
            quantization.get("max_multiplier", 2.0)
        )
        if not 0.0 < self.group_step_min < self.group_step_max:
            raise ValueError(
                "semantic group quantization bounds must satisfy 0 < min < max"
            )
        initial_steps = tuple(
            float(value)
            for value in quantization.get("initial", (1.0, 1.0, 1.0))
        )
        if len(initial_steps) != len(self.group_names) or any(
            not self.group_step_min < value < self.group_step_max
            for value in initial_steps
        ):
            raise ValueError(
                "semantic group quantization initial values must contain three "
                "values strictly inside the configured bounds"
            )
        fractions = torch.tensor(
            [
                (value - self.group_step_min)
                / (self.group_step_max - self.group_step_min)
                for value in initial_steps
            ],
            dtype=torch.float32,
        )
        self.semantic_group_step_logits = nn.Parameter(
            torch.logit(fractions)
        )
        self.semantic_group_step_logits.requires_grad_(
            bool(quantization.get("learnable", True))
        )

        self.group_probability_enabled = bool(
            probability.get("enabled", True)
        )
        self.group_scale_log_limit = math.log(
            float(probability.get("max_scale_gain", 4.0))
        )
        self.group_mean_log_limit = math.log(
            float(probability.get("max_mean_gain", 2.0))
        )
        self.group_mean_bias_limit = float(
            probability.get("max_mean_bias", 8.0)
        )
        if (
            self.group_scale_log_limit <= 0.0
            or self.group_mean_log_limit <= 0.0
            or self.group_mean_bias_limit <= 0.0
        ):
            raise ValueError(
                "semantic group probability limits must be greater than one "
                "for gains and positive for mean bias"
            )
        self.semantic_group_scale_raw = nn.Parameter(torch.zeros(3))
        self.semantic_group_mean_gain_raw = nn.Parameter(torch.zeros(3))
        self.semantic_group_mean_bias_raw = nn.Parameter(torch.zeros(3))
        if not self.group_probability_enabled:
            self.semantic_group_scale_raw.requires_grad_(False)
            self.semantic_group_mean_gain_raw.requires_grad_(False)
            self.semantic_group_mean_bias_raw.requires_grad_(False)
        channel_group_index = torch.repeat_interleave(
            torch.arange(3, dtype=torch.long),
            torch.tensor(self.group_channels, dtype=torch.long),
        )
        self.register_buffer(
            "_semantic_group_index",
            channel_group_index,
            persistent=False,
        )

    def group_quant_multipliers(self) -> torch.Tensor:
        fraction = torch.sigmoid(self.semantic_group_step_logits.float())
        return self.group_step_min + (
            self.group_step_max - self.group_step_min
        ) * fraction

    def group_probability_parameters(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.group_probability_enabled:
            one = self.semantic_group_scale_raw.new_ones(3)
            zero = self.semantic_group_scale_raw.new_zeros(3)
            return one, one, zero
        scale_gain = torch.exp(
            self.group_scale_log_limit
            * torch.tanh(self.semantic_group_scale_raw.float())
        )
        mean_gain = torch.exp(
            self.group_mean_log_limit
            * torch.tanh(self.semantic_group_mean_gain_raw.float())
        )
        mean_bias = self.group_mean_bias_limit * torch.tanh(
            self.semantic_group_mean_bias_raw.float()
        )
        return scale_gain, mean_gain, mean_bias

    def _expand_groups(self, values: torch.Tensor) -> torch.Tensor:
        return values[self._semantic_group_index].reshape(1, self.M, 1, 1)

    def channel_quant_steps(self) -> torch.Tensor:
        base_steps = super().channel_quant_steps()
        group_steps = self._expand_groups(self.group_quant_multipliers()).to(
            device=base_steps.device, dtype=base_steps.dtype
        )
        return base_steps * group_steps

    def decode_parameters(
        self,
        z_hat: torch.Tensor,
        target_size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scales, means = super().decode_parameters(z_hat, target_size)
        scale_gain, mean_gain, mean_bias = (
            self.group_probability_parameters()
        )
        scale_gain = self._expand_groups(scale_gain).to(scales.device)
        mean_gain = self._expand_groups(mean_gain).to(means.device)
        mean_bias = self._expand_groups(mean_bias).to(means.device)
        return (
            bounded_scale(scales * scale_gain),
            (means * mean_gain + mean_bias).clamp(-128.0, 127.0),
        )

    def group_slices(self) -> tuple[slice, slice, slice]:
        boundaries = [0]
        for channels in self.group_channels:
            boundaries.append(boundaries[-1] + channels)
        return tuple(
            slice(boundaries[index], boundaries[index + 1])
            for index in range(3)
        )


class CheckerboardContext(nn.Module):
    """Lightweight two-pass context prediction from checkerboard anchors."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            channels, channels, kernel_size=5, padding=2, groups=channels
        )
        self.projection = nn.Conv2d(channels, 2 * channels, kernel_size=1)
        # Start exactly at the hyperprior-only model and learn context gradually.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale_delta, mean_delta = self.projection(
            F.gelu(self.depthwise(anchors.float()))
        ).chunk(2, dim=1)
        return scale_delta.clamp(-2.0, 2.0), mean_delta.clamp(-16.0, 16.0)


class TaskCheckerboardEntropyModel(TaskHyperpriorEntropyModel):
    """Signed mean-scale hyperprior with parallel checkerboard context.

    Anchors are decoded together from hyperprior parameters.  One convolutional
    context pass then predicts parameter corrections for all non-anchor symbols,
    avoiding serial raster-order entropy decoding.
    """

    def __init__(
        self,
        M: int = 192,
        N: int = 128,
        base_channels: int = 128,
        qconfig: NonUniformQuantizationConfig | None = None,
        soft_quantizer: dict | None = None,
        predict_mean: bool = True,
        context_enabled: bool = True,
    ) -> None:
        super().__init__(
            M=M,
            N=N,
            qconfig=qconfig,
            soft_quantizer=soft_quantizer,
            predict_mean=predict_mean,
        )
        self.base_channels = int(base_channels)
        self.context_enabled = bool(context_enabled)
        if not 0 < self.base_channels < self.M:
            raise ValueError("checkerboard entropy model requires 0 < base_channels < M")
        self.context_model = CheckerboardContext(self.M)
        if not self.context_enabled:
            self.context_model.requires_grad_(False)

    def hyper_analysis(self, y: torch.Tensor) -> torch.Tensor:
        """Use the statistic required by the configured conditional model.

        A scale-only Hyperprior must analyze ``abs(y)``.  Signed analysis is
        useful only when the hyper-synthesis also predicts a conditional mean.
        Keeping these cases separate is required for compatibility with the
        standard scale-Hyperprior rate-distortion formulation.
        """
        with torch.autocast(device_type=y.device.type, enabled=False):
            values = y.float() if self.predict_mean else y.float().abs()
            return self.hyper_encoder(values)

    @staticmethod
    def checkerboard_anchor_mask(y: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(y.shape[-2], device=y.device).view(-1, 1)
        cols = torch.arange(y.shape[-1], device=y.device).view(1, -1)
        return ((rows + cols) % 2 == 0).view(1, 1, y.shape[-2], y.shape[-1])

    def spatial_quant_steps(
        self,
        y: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        if active_mask.shape != y.shape:
            raise ValueError("active channel mask must match the latent shape")
        steps = torch.full_like(y, float(self.qconfig.cold_quant_step))
        task_active = active_mask[:, self.base_channels:]
        steps[:, self.base_channels:] = torch.where(
            task_active,
            y.new_tensor(float(self.qconfig.hot_quant_step)),
            y.new_tensor(float(self.qconfig.hot_quant_step)),
        )
        return steps

    def refine_parameters(
        self,
        scales: torch.Tensor,
        means: torch.Tensor,
        anchor_y_hat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.context_enabled:
            return scales, means
        scale_delta, mean_delta = self.context_model(anchor_y_hat)
        refined_scales = bounded_scale(
            scales.float() * torch.exp(scale_delta)
        )
        refined_means = (means.float() + mean_delta).clamp(-128.0, 127.0)
        return refined_scales, refined_means

    @staticmethod
    def _gaussian_likelihood(
        values: torch.Tensor,
        scales: torch.Tensor,
        means: torch.Tensor,
        steps: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=values.device.type, enabled=False):
            half_step = 0.5 * steps.float()
            upper = (values.float() + half_step - means.float()) / scales.float()
            lower = (values.float() - half_step - means.float()) / scales.float()
            probability = 0.5 * (
                torch.erf(upper / math.sqrt(2.0))
                - torch.erf(lower / math.sqrt(2.0))
            )
        return probability.clamp_min(1e-9)

    def forward(
        self,
        y: torch.Tensor,
        active_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if active_mask is None:
            active_mask = torch.ones_like(y, dtype=torch.bool)
        else:
            active_mask = active_mask.to(device=y.device, dtype=torch.bool)
        z = self.hyper_analysis(y)
        z_steps = self.z_quant_steps().to(y.device)
        z_hat, z_likelihoods = self.entropy_bottleneck(
            z,
            noise_amplitude=float(self.noise_amplitude.item()),
            universal_dither=self.universal_dither_enabled,
            dither_phases=self.dither_phases,
            dither_seed=self.z_dither_seed,
            quant_steps=z_steps,
            deployment_mix=float(self.deployment_mix.item()),
        )
        scales, means = self.decode_parameters(z_hat, y.shape[-2:])
        spatial_steps = self.spatial_quant_steps(y, active_mask)
        y_hat, steps = self.quantize_y(y, spatial_steps)
        y_hat = torch.where(active_mask, y_hat, torch.zeros_like(y_hat))

        anchor_spatial = self.checkerboard_anchor_mask(y)
        anchor_active = anchor_spatial & active_mask
        anchor_context = torch.where(
            anchor_active, y_hat, torch.zeros_like(y_hat)
        )
        context_scales, context_means = self.refine_parameters(
            scales, means, anchor_context
        )
        nonanchor_spatial = ~anchor_spatial
        selected_scales = torch.where(anchor_spatial, scales, context_scales)
        selected_means = torch.where(anchor_spatial, means, context_means)
        y_likelihoods = self._gaussian_likelihood(
            y_hat, selected_scales, selected_means, steps
        )
        y_likelihoods = torch.where(
            active_mask & (anchor_spatial | nonanchor_spatial),
            y_likelihoods,
            torch.ones_like(y_likelihoods),
        )
        return y_hat, y_likelihoods, z_likelihoods
