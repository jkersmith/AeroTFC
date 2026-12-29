"""Two-pass checkerboard rANS codec for the V10 task-scalable latent."""

from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .conditional_rans import (
    RANS_TOTAL,
    Y_RESIDUAL_MAX,
    Y_RESIDUAL_MIN,
    Y_SYMBOLS,
    Z_MAX,
    Z_MIN,
    _channel_quant_steps,
    _compact_symbol_indexes,
    _compact_symbol_indexes_torch,
    _decode_compact_indexes,
    _decode_indexes,
    _dither_parameters,
    _encode_compact_indexes,
    _encode_indexes,
    _encode_signed_varints,
    _factorized_z_dither_cdf,
    _factorized_z_dither_frequencies_torch,
    _factorized_z_frequencies_torch,
    _gaussian_compact_frequencies_torch,
    _gaussian_dither_frequencies_torch,
    _gaussian_frequencies_torch,
    _hyper_analysis,
    _hyper_parameters,
    _lookup_from_cdfs,
    _scale_indexes,
    _scale_indexes_torch,
    _signed_bounds,
    _z_dither_model_indexes,
    _z_dither_model_indexes_torch,
    _z_model_indexes,
    _z_model_indexes_torch,
    _z_quant_steps,
    gaussian_cdf_bank,
    gaussian_compact_cdf_bank,
    gaussian_dither_cdf_bank,
)
from .nonuniform_quantization import (
    NonUniformQuantizationConfig,
    _compress_stream,
    _decompress_stream,
)
from .universal_dither import deterministic_dither, dithered_symbols


def _active_masks(
    task_mask_h8: torch.Tensor,
    y_shape: Sequence[int],
    base_channels: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = map(int, y_shape)
    if task_mask_h8.dim() == 3:
        task_mask_h8 = task_mask_h8.unsqueeze(1)
    if task_mask_h8.shape[-2:] != (2 * h, 2 * w):
        task_mask_h8 = F.interpolate(
            task_mask_h8.float(), size=(2 * h, 2 * w), mode="nearest"
        )
    if task_mask_h8.shape != (b, 1, 2 * h, 2 * w):
        raise ValueError("V10 task mask must have shape [B,1,2H,2W]")
    task_channels = c - int(base_channels)
    if task_channels <= 0 or task_channels % 4:
        raise ValueError("packed V10 task channel count must be positive and divisible by 4")
    task_features = task_channels // 4
    packed = F.pixel_unshuffle(task_mask_h8.float(), 2) >= 0.5
    packed = packed.repeat(1, task_features, 1, 1).to(device)
    base = torch.ones(b, int(base_channels), h, w, dtype=torch.bool, device=device)
    active = torch.cat((base, packed), dim=1)
    hot = torch.cat((torch.zeros_like(base), packed), dim=1)
    return active, hot


def _checkerboard_masks(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(y.shape[-2], device=y.device).view(-1, 1)
    cols = torch.arange(y.shape[-1], device=y.device).view(1, -1)
    anchor = ((rows + cols) % 2 == 0).view(1, 1, y.shape[-2], y.shape[-1])
    return anchor.expand_as(y), (~anchor).expand_as(y)


def _latent_steps(
    entropy_model: torch.nn.Module,
    y: torch.Tensor,
    hot: torch.Tensor,
    config: NonUniformQuantizationConfig,
) -> torch.Tensor:
    spatial = torch.where(
        hot,
        y.new_tensor(float(config.hot_quant_step)),
        y.new_tensor(float(config.cold_quant_step)),
    )
    return _channel_quant_steps(entropy_model, spatial)


def _quantized_latent(
    entropy_model: torch.nn.Module,
    y: torch.Tensor,
    steps: torch.Tensor,
    hot: torch.Tensor,
    active: torch.Tensor,
    config: NonUniformQuantizationConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    dither_enabled, phases, seed = _dither_parameters(entropy_model)
    if dither_enabled:
        symbols, _, phase_indexes = dithered_symbols(y.float(), steps, phases=phases, seed=seed)
        offsets, _ = deterministic_dither(
            y.shape, phases=phases, seed=seed, device=y.device, dtype=torch.float32
        )
    else:
        symbols = torch.round(y.float() / steps)
        phase_indexes = None
        offsets = None
    if config.base_symbol_mode == "bounded":
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        symbols = symbols.clamp(
            torch.where(hot, hot_lo, cold_lo),
            torch.where(hot, hot_hi, cold_hi),
        )
    symbols = torch.where(active, symbols, torch.zeros_like(symbols)).to(torch.int16)
    reconstructed = symbols.float()
    if offsets is not None:
        reconstructed = reconstructed + offsets
    reconstructed = torch.where(active, reconstructed * steps, torch.zeros_like(y))
    return symbols, reconstructed, phase_indexes, offsets


def _encode_symbol_subset(
    symbols: torch.Tensor,
    scales: torch.Tensor,
    means: torch.Tensor,
    steps: torch.Tensor,
    selected: torch.Tensor,
    phase_indexes: torch.Tensor | None,
    config: NonUniformQuantizationConfig,
    hot: torch.Tensor,
    dither_phases: int,
) -> tuple[bytes, float, int]:
    centers = torch.round(means / steps)
    if config.base_symbol_mode == "bounded":
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        centers = centers.clamp(
            torch.where(hot, hot_lo, cold_lo),
            torch.where(hot, hot_hi, cold_hi),
        )
    residuals = symbols.to(torch.int32) - centers.to(torch.int32)
    dither_enabled = phase_indexes is not None
    phase_count = int(dither_phases) if dither_enabled else 1
    models = _scale_indexes_torch(scales / steps)
    if dither_enabled:
        models = models * phase_count + phase_indexes
    values = residuals[selected].detach().cpu().numpy().astype(np.int16)
    model_values = models[selected].detach().cpu().numpy().astype(np.int16)
    if config.rans_compact_alphabet:
        _, cdfs, _ = gaussian_compact_cdf_bank(config.rans_y_core_radius, phase_count)
        indexes, _ = _compact_symbol_indexes(values, config.rans_y_core_radius)
        stream, escapes = _encode_compact_indexes(
            values, model_values, cdfs, config.rans_y_core_radius
        )
    else:
        if values.size and (values.min() < Y_RESIDUAL_MIN or values.max() > Y_RESIDUAL_MAX):
            raise ValueError("checkerboard residual is outside the rANS alphabet")
        if dither_enabled:
            _, cdfs, _ = gaussian_dither_cdf_bank(phase_count)
        else:
            _, cdfs, _ = gaussian_cdf_bank()
        indexes = values - Y_RESIDUAL_MIN
        stream = _encode_indexes(indexes, model_values, cdfs)
        escapes = 0
    frequencies = cdfs[model_values, indexes + 1] - cdfs[model_values, indexes]
    bits = float(np.sum(-np.log2(frequencies.astype(np.float64) / RANS_TOTAL)))
    bits += 8.0 * escapes
    return stream, bits, escapes


def _decode_symbol_subset(
    stream: bytes,
    output_symbols: torch.Tensor,
    scales: torch.Tensor,
    means: torch.Tensor,
    steps: torch.Tensor,
    selected: torch.Tensor,
    phase_indexes: torch.Tensor | None,
    config: NonUniformQuantizationConfig,
    hot: torch.Tensor,
    dither_phases: int,
) -> None:
    centers = torch.round(means / steps)
    if config.base_symbol_mode == "bounded":
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        centers = centers.clamp(
            torch.where(hot, hot_lo, cold_lo),
            torch.where(hot, hot_hi, cold_hi),
        )
    models = _scale_indexes_torch(scales / steps)
    dither_enabled = phase_indexes is not None
    phase_count = 1
    if dither_enabled:
        phase_count = int(dither_phases)
        models = models * phase_count + phase_indexes
    model_values = models[selected].detach().cpu().numpy().astype(np.int16)
    if config.rans_compact_alphabet:
        _, cdfs, lookup = gaussian_compact_cdf_bank(
            config.rans_y_core_radius, phase_count
        )
        residuals = _decode_compact_indexes(
            stream, model_values, cdfs, lookup, config.rans_y_core_radius
        )
    else:
        if dither_enabled:
            _, cdfs, lookup = gaussian_dither_cdf_bank(phase_count)
        else:
            _, cdfs, lookup = gaussian_cdf_bank()
        indexes = _decode_indexes(stream, model_values, cdfs, lookup)
        residuals = indexes.astype(np.int16) + Y_RESIDUAL_MIN
    flat = output_symbols.view(-1)
    selected_flat = selected.reshape(-1)
    positions = torch.nonzero(selected_flat, as_tuple=False).squeeze(1)
    center_values = centers[selected].to(torch.int32)
    decoded = torch.from_numpy(residuals.astype(np.int32)).to(centers.device)
    flat[positions] = (decoded + center_values).to(torch.int16)


def _encode_z(
    entropy_model: torch.nn.Module,
    y: torch.Tensor,
    config: NonUniformQuantizationConfig,
) -> tuple[bytes, torch.Tensor, tuple[int, ...], float, int]:
    dither_enabled, phases, seed = _dither_parameters(entropy_model)
    z_seed = int(getattr(entropy_model, "z_dither_seed", seed + 104_729))
    z = _hyper_analysis(entropy_model, y)
    steps = _z_quant_steps(entropy_model, z)
    phase_indexes = None
    if dither_enabled:
        symbols, _, phase_indexes = dithered_symbols(z, steps, phases=phases, seed=z_seed)
        symbols = symbols.clamp(Z_MIN, Z_MAX).to(torch.int16)
        offsets, _ = deterministic_dither(
            z.shape, phases=phases, seed=z_seed, device=z.device, dtype=torch.float32
        )
        z_hat = (symbols.float() + offsets) * steps
    else:
        symbols = torch.round(z / steps).clamp(Z_MIN, Z_MAX).to(torch.int16)
        z_hat = symbols.float() * steps
    phase_count = phases if dither_enabled else 1
    cdfs = _factorized_z_dither_cdf(
        entropy_model.entropy_bottleneck,
        phase_count,
        quant_steps=steps,
        core_radius=(config.rans_z_core_radius if config.rans_compact_alphabet else None),
    )
    base_models = cdfs.shape[0] // phase_count
    if dither_enabled:
        models = _z_dither_model_indexes(symbols.shape, base_models, phases, phase_indexes)
    else:
        models = _z_model_indexes(symbols.shape, base_models)
    values = symbols.cpu().numpy().reshape(-1).astype(np.int16)
    if config.rans_compact_alphabet:
        indexes, _ = _compact_symbol_indexes(values, config.rans_z_core_radius)
        stream, escapes = _encode_compact_indexes(
            values, models, cdfs, config.rans_z_core_radius
        )
    else:
        indexes = values - Z_MIN
        stream = _encode_indexes(indexes, models, cdfs)
        escapes = 0
    frequencies = cdfs[models, indexes + 1] - cdfs[models, indexes]
    bits = float(np.sum(-np.log2(frequencies.astype(np.float64) / RANS_TOTAL)))
    bits += 8.0 * escapes
    return stream, z_hat, tuple(symbols.shape), bits, escapes


def _decode_z(
    entropy_model: torch.nn.Module,
    stream: bytes,
    z_shape: Sequence[int],
    config: NonUniformQuantizationConfig,
) -> torch.Tensor:
    device = next(entropy_model.parameters()).device
    shape = tuple(map(int, z_shape))
    empty = torch.empty(shape, device=device)
    steps = _z_quant_steps(entropy_model, empty)
    dither_enabled, phases, seed = _dither_parameters(entropy_model)
    z_seed = int(getattr(entropy_model, "z_dither_seed", seed + 104_729))
    if dither_enabled:
        offsets, phase_indexes = deterministic_dither(
            shape, phases=phases, seed=z_seed, device=device, dtype=torch.float32
        )
    else:
        offsets = None
        phase_indexes = None
    phase_count = phases if dither_enabled else 1
    cdfs = _factorized_z_dither_cdf(
        entropy_model.entropy_bottleneck,
        phase_count,
        quant_steps=steps,
        core_radius=(config.rans_z_core_radius if config.rans_compact_alphabet else None),
    )
    base_models = cdfs.shape[0] // phase_count
    if dither_enabled:
        models = _z_dither_model_indexes(shape, base_models, phases, phase_indexes)
    else:
        models = _z_model_indexes(shape, base_models)
    lookup = _lookup_from_cdfs(cdfs)
    if config.rans_compact_alphabet:
        values = _decode_compact_indexes(
            stream, models, cdfs, lookup, config.rans_z_core_radius
        )
    else:
        indexes = _decode_indexes(stream, models, cdfs, lookup)
        values = indexes.astype(np.int16) + Z_MIN
    z_hat = torch.from_numpy(values.astype(np.int16).reshape(shape)).to(device).float()
    if offsets is not None:
        z_hat = z_hat + offsets
    return z_hat * steps


class CheckerboardConditionalRansCodec:
    """V10 sparse-task codec with two parallel checkerboard symbol passes."""

    codec_name = "conditional-rans-v3-checkerboard"

    @staticmethod
    def rate_bits(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        task_mask_h8: torch.Tensor,
        base_channels: int,
        exact_forward: bool = True,
    ) -> dict[str, torch.Tensor]:
        config.validate()
        active, hot = _active_masks(task_mask_h8, y.shape, base_channels, y.device)
        steps = _latent_steps(entropy_model, y, hot, config)
        symbols, deployment_hat, phase_indexes, _ = _quantized_latent(
            entropy_model, y, steps, hot, active, config
        )
        anchor, nonanchor = _checkerboard_masks(y)

        z = _hyper_analysis(entropy_model, y)
        z_steps = _z_quant_steps(entropy_model, z)
        dither_enabled, dither_phases, dither_seed = _dither_parameters(
            entropy_model
        )
        z_dither_seed = int(
            getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)
        )
        z_phase_indexes = None
        if dither_enabled:
            z_integer, _, z_phase_indexes = dithered_symbols(
                z.float(), z_steps, phases=dither_phases, seed=z_dither_seed
            )
            z_integer = z_integer.clamp(Z_MIN, Z_MAX)
            z_offsets, _ = deterministic_dither(
                z.shape,
                phases=dither_phases,
                seed=z_dither_seed,
                device=z.device,
                dtype=torch.float32,
            )
            z_deployment_hat = (z_integer.float() + z_offsets) * z_steps
        else:
            z_integer = torch.round(z / z_steps).clamp(Z_MIN, Z_MAX)
            z_deployment_hat = z_integer.float() * z_steps
        if entropy_model.training and torch.is_grad_enabled():
            amplitude = float(getattr(entropy_model, "noise_amplitude", y.new_tensor(1.0)).item())
            z_hat = z + torch.empty_like(z).uniform_(-0.5, 0.5) * z_steps * amplitude
        else:
            z_hat = z_deployment_hat
        scales, means = _hyper_parameters(entropy_model, z_hat, y.shape[-2:])
        anchor_context = torch.where(anchor & active, y_hat, torch.zeros_like(y_hat))
        context_scales, context_means = entropy_model.refine_parameters(
            scales, means, anchor_context
        )

        def subset_bits(selected, subset_scales, subset_means):
            centers = torch.round(subset_means / steps)
            if config.base_symbol_mode == "bounded":
                hot_lo, hot_hi = _signed_bounds(config.hot_bits)
                cold_lo, cold_hi = _signed_bounds(config.cold_bits)
                centers = centers.clamp(
                    torch.where(hot, hot_lo, cold_lo),
                    torch.where(hot, hot_hi, cold_hi),
                )
            residuals = symbols.to(torch.long) - centers.to(torch.long)
            models = _scale_indexes_torch(subset_scales / steps)
            dither_enabled, phases, _ = _dither_parameters(entropy_model)
            if dither_enabled:
                models = models * phases + phase_indexes
                frequencies = _gaussian_compact_frequencies_torch(
                    y.device, config.rans_y_core_radius, phases
                ) if config.rans_compact_alphabet else _gaussian_dither_frequencies_torch(y.device, phases)
            else:
                frequencies = _gaussian_compact_frequencies_torch(
                    y.device, config.rans_y_core_radius, 1
                ) if config.rans_compact_alphabet else _gaussian_frequencies_torch(y.device)
            selected_residuals = residuals[selected]
            if config.rans_compact_alphabet:
                indexes = _compact_symbol_indexes_torch(
                    selected_residuals, config.rans_y_core_radius
                )
                escaped = selected_residuals[
                    selected_residuals.abs() > config.rans_y_core_radius
                ].detach().cpu().numpy()
                escape_bits = y.new_tensor(8.0 * len(_encode_signed_varints(escaped)))
            else:
                indexes = selected_residuals - Y_RESIDUAL_MIN
                if indexes.numel() and (indexes.min() < 0 or indexes.max() >= Y_SYMBOLS):
                    raise ValueError("checkerboard residual is outside the rANS alphabet")
                escape_bits = y.new_zeros(())
            exact = -torch.log2(
                frequencies[models[selected], indexes].double() / RANS_TOTAL
            ).sum().float() + escape_bits
            half = 0.5 * steps[selected].float()
            upper = (y_hat[selected].float() + half - subset_means[selected]) / subset_scales[selected]
            lower = (y_hat[selected].float() - half - subset_means[selected]) / subset_scales[selected]
            probability = 0.5 * (
                torch.erf(upper / math.sqrt(2.0)) - torch.erf(lower / math.sqrt(2.0))
            )
            proxy = -torch.log2(probability.clamp_min(1e-9)).sum()
            return proxy + (exact - proxy.detach()) if exact_forward else proxy, exact.detach()

        anchor_bits, exact_anchor = subset_bits(anchor & active, scales, means)
        nonanchor_bits, exact_nonanchor = subset_bits(
            nonanchor & active, context_scales, context_means
        )
        z_likelihood = entropy_model.entropy_bottleneck._likelihood(z_hat, quant_steps=z_steps)
        z_proxy_bits = -torch.log2(z_likelihood.clamp_min(1e-9)).sum()
        with torch.no_grad():
            z_phase_count = dither_phases if dither_enabled else 1
            z_frequencies = _factorized_z_dither_frequencies_torch(
                entropy_model.entropy_bottleneck,
                z_phase_count,
                quant_steps=z_steps,
                core_radius=(
                    config.rans_z_core_radius
                    if config.rans_compact_alphabet else None
                ),
            )
            base_models = z_frequencies.shape[0] // z_phase_count
            if dither_enabled:
                z_models = _z_dither_model_indexes_torch(
                    z_integer.shape,
                    base_models,
                    dither_phases,
                    z_phase_indexes,
                    y.device,
                )
            else:
                z_models = _z_model_indexes_torch(
                    z_integer.shape, base_models, y.device
                )
            if config.rans_compact_alphabet:
                z_symbols = _compact_symbol_indexes_torch(
                    z_integer, config.rans_z_core_radius
                ).reshape(-1)
                escaped = z_integer[
                    z_integer.abs() > config.rans_z_core_radius
                ].detach().cpu().numpy()
                z_escape_bits = z.new_tensor(
                    8.0 * len(_encode_signed_varints(escaped))
                )
            else:
                z_symbols = (z_integer.to(torch.long) - Z_MIN).reshape(-1)
                z_escape_bits = z.new_zeros(())
            exact_z = -torch.log2(
                z_frequencies[z_models, z_symbols].double() / RANS_TOTAL
            ).sum().float() + z_escape_bits
        z_bits = (
            z_proxy_bits + (exact_z - z_proxy_bits.detach())
            if exact_forward else z_proxy_bits
        )
        return {
            "y_bits": anchor_bits + nonanchor_bits,
            "z_bits": z_bits,
            "probability_bits": anchor_bits + nonanchor_bits + z_bits,
            "exact_y_bits": exact_anchor + exact_nonanchor,
            "exact_z_bits": exact_z,
            "exact_probability_bits": exact_anchor + exact_nonanchor + exact_z,
        }

    @staticmethod
    @torch.no_grad()
    def encode(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        config: NonUniformQuantizationConfig,
        task_mask_h8: torch.Tensor,
        base_channels: int,
    ) -> tuple[list[bytes], list[bytes], tuple[int, ...], dict[str, Any]]:
        config.validate()
        started = time.perf_counter()
        device = next(entropy_model.parameters()).device
        y = y.to(device=device, dtype=torch.float32)
        task_mask_h8 = F.interpolate(
            task_mask_h8.float().to(device), size=(2 * y.shape[-2], 2 * y.shape[-1]), mode="nearest"
        ) >= 0.5
        active, hot = _active_masks(task_mask_h8, y.shape, base_channels, device)
        steps = _latent_steps(entropy_model, y, hot, config)
        symbols, y_hat, phase_indexes, _ = _quantized_latent(
            entropy_model, y, steps, hot, active, config
        )
        dither_enabled, phases, dither_seed = _dither_parameters(entropy_model)
        z_stream, z_hat, z_shape, z_bits, z_escapes = _encode_z(
            entropy_model, y, config
        )
        scales, means = _hyper_parameters(entropy_model, z_hat, y.shape[-2:])
        anchor, nonanchor = _checkerboard_masks(y)
        anchor_stream, anchor_bits, anchor_escapes = _encode_symbol_subset(
            symbols, scales, means, steps, anchor & active, phase_indexes,
            config, hot, phases
        )
        anchor_context = torch.where(anchor & active, y_hat, torch.zeros_like(y))
        context_scales, context_means = entropy_model.refine_parameters(
            scales, means, anchor_context
        )
        nonanchor_stream, nonanchor_bits, nonanchor_escapes = _encode_symbol_subset(
            symbols, context_scales, context_means, steps,
            nonanchor & active, phase_indexes, config, hot, phases
        )
        mask_flat = task_mask_h8.detach().cpu().numpy().reshape(-1).astype(np.uint8)
        mask_stream = _compress_stream(
            np.packbits(mask_flat, bitorder="little").tobytes(), config
        )
        probability_bits = anchor_bits + nonanchor_bits + z_bits
        coded_bytes = sum(map(len, (mask_stream, anchor_stream, nonanchor_stream, z_stream)))
        stats = {
            "codec": CheckerboardConditionalRansCodec.codec_name,
            "entropy_codec": CheckerboardConditionalRansCodec.codec_name,
            "base_symbol_mode": config.base_symbol_mode,
            "base_channels": int(base_channels),
            "hot_bits": config.hot_bits,
            "cold_bits": config.cold_bits,
            "hot_threshold": config.hot_threshold,
            "hot_ratio_target": config.hot_ratio,
            "hot_ratio": float(mask_flat.mean()) if mask_flat.size else 0.0,
            "hot_quant_step": config.hot_quant_step,
            "cold_quant_step": config.cold_quant_step,
            "mask_entropy_codec": config.entropy_codec,
            "entropy_level": config.entropy_level,
            "zlib_level": config.zlib_level,
            "universal_dither": dither_enabled,
            "dither_phases": phases if dither_enabled else 0,
            "dither_seed": dither_seed if dither_enabled else 0,
            "z_dither_seed": int(getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)) if dither_enabled else 0,
            "rans_compact_alphabet": config.rans_compact_alphabet,
            "rans_y_core_radius": config.rans_y_core_radius,
            "rans_z_core_radius": config.rans_z_core_radius,
            "rans_y_escape_bytes": anchor_escapes + nonanchor_escapes,
            "rans_z_escape_bytes": z_escapes,
            "probability_bits": probability_bits,
            "probability_bytes": probability_bits / 8.0,
            "coded_bytes": coded_bytes,
            "model_stream_bytes": len(anchor_stream) + len(nonanchor_stream) + len(z_stream),
            "mask_stream_bytes": len(mask_stream),
            "rate_gap": coded_bytes / max(probability_bits / 8.0 + len(mask_stream), 1.0),
            "entropy_encode_seconds": time.perf_counter() - started,
        }
        return [mask_stream, anchor_stream, nonanchor_stream], [z_stream], z_shape, stats

    @staticmethod
    @torch.no_grad()
    def decode(
        entropy_model: torch.nn.Module,
        y_streams: Sequence[bytes],
        z_streams: Sequence[bytes],
        y_shape: Sequence[int],
        z_shape: Sequence[int],
        config: NonUniformQuantizationConfig,
        base_channels: int,
        device: torch.device | str,
    ) -> torch.Tensor:
        if len(y_streams) != 3 or len(z_streams) != 1:
            raise ValueError("checkerboard-rANS stream counts are invalid")
        model_device = next(entropy_model.parameters()).device
        b, c, h, w = map(int, y_shape)
        raw = _decompress_stream(y_streams[0], config)
        bits = np.unpackbits(
            np.frombuffer(raw, dtype=np.uint8), bitorder="little", count=b * 2 * h * 2 * w
        )
        task_mask = torch.from_numpy(bits.reshape(b, 1, 2 * h, 2 * w).astype(np.bool_)).to(model_device)
        empty_y = torch.empty((b, c, h, w), device=model_device)
        active, hot = _active_masks(task_mask, empty_y.shape, base_channels, model_device)
        steps = _latent_steps(entropy_model, empty_y, hot, config)
        dither_enabled, phases, seed = _dither_parameters(entropy_model)
        if dither_enabled:
            offsets, phase_indexes = deterministic_dither(
                empty_y.shape, phases=phases, seed=seed, device=model_device, dtype=torch.float32
            )
        else:
            offsets = None
            phase_indexes = None
        z_hat = _decode_z(entropy_model, z_streams[0], z_shape, config)
        scales, means = _hyper_parameters(entropy_model, z_hat, (h, w))
        symbols = torch.zeros((b, c, h, w), dtype=torch.int16, device=model_device)
        anchor, nonanchor = _checkerboard_masks(empty_y)
        _decode_symbol_subset(
            y_streams[1], symbols, scales, means, steps,
            anchor & active, phase_indexes, config, hot, phases
        )
        anchor_hat = symbols.float()
        if offsets is not None:
            anchor_hat = anchor_hat + offsets
        anchor_hat = torch.where(anchor & active, anchor_hat * steps, torch.zeros_like(empty_y))
        context_scales, context_means = entropy_model.refine_parameters(
            scales, means, anchor_hat
        )
        _decode_symbol_subset(
            y_streams[2], symbols, context_scales, context_means, steps,
            nonanchor & active, phase_indexes, config, hot, phases
        )
        result = symbols.float()
        if offsets is not None:
            result = result + offsets
        result = torch.where(active, result * steps, torch.zeros_like(result))
        return result.to(device)
