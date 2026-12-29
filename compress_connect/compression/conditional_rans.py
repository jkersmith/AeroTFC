"""Indexed rANS entropy coding driven by SDRF-Net's learned hyperprior.

The codec uses a compact bank of zero-mean Gaussian CDFs indexed by the
hyper-decoder scale prediction. Integer-rounded means shift the coded symbols.
This keeps the probability model identical at the encoder and decoder without
serializing per-pixel CDF tables.
"""

from __future__ import annotations

from functools import lru_cache
import math
import struct
import time
from typing import Any, Sequence

import numpy as np
import torch

from .nonuniform_quantization import (
    NonUniformQuantizationConfig,
    _build_hot_mask,
    _compress_stream,
    _decompress_stream,
    _signed_bounds,
    resize_importance_to_latent,
)
from .universal_dither import deterministic_dither, dithered_symbols

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*_args, **_kwargs):
        def decorator(function):
            return function
        return decorator


RANS_PRECISION = 12
RANS_TOTAL = 1 << RANS_PRECISION
RANS_MASK = RANS_TOTAL - 1
RANS_LOWER_BOUND = 1 << 23
Y_RESIDUAL_MIN = -255
Y_RESIDUAL_MAX = 255
Y_SYMBOLS = Y_RESIDUAL_MAX - Y_RESIDUAL_MIN + 1
Z_MIN = -128
Z_MAX = 127
Z_SYMBOLS = Z_MAX - Z_MIN + 1
SCALE_LEVELS = 64
SCALE_MIN = 0.11
SCALE_MAX = 64.0
COMPACT_STREAM_MAGIC = b"RCE1"


@njit(cache=True)
def _rans_encode(starts: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    count = starts.size
    scratch = np.empty(count * 2 + 16, dtype=np.uint8)
    position = 0
    state = np.uint64(RANS_LOWER_BOUND)
    for index in range(count - 1, -1, -1):
        start = np.uint64(starts[index])
        frequency = np.uint64(frequencies[index])
        threshold = np.uint64(
            ((RANS_LOWER_BOUND >> RANS_PRECISION) << 8)
        ) * frequency
        while state >= threshold:
            scratch[position] = np.uint8(state & np.uint64(0xFF))
            position += 1
            state >>= np.uint64(8)
        state = (
            (state // frequency) * np.uint64(RANS_TOTAL)
            + (state % frequency)
            + start
        )

    result = np.empty(position + 4, dtype=np.uint8)
    for byte_index in range(4):
        result[byte_index] = np.uint8(
            (state >> np.uint64(byte_index * 8)) & np.uint64(0xFF)
        )
    for index in range(position):
        result[4 + index] = scratch[position - index - 1]
    return result


@njit(cache=True)
def _rans_decode(
    data: np.ndarray,
    model_indexes: np.ndarray,
    cdfs: np.ndarray,
    lookup: np.ndarray,
) -> np.ndarray:
    if data.size < 4:
        raise ValueError("rANS stream is truncated")
    state = np.uint64(0)
    for byte_index in range(4):
        state |= np.uint64(data[byte_index]) << np.uint64(byte_index * 8)
    position = 4
    output = np.empty(model_indexes.size, dtype=np.int16)
    for index in range(model_indexes.size):
        model = int(model_indexes[index])
        cumulative = int(state & np.uint64(RANS_MASK))
        symbol = int(lookup[model, cumulative])
        start = int(cdfs[model, symbol])
        frequency = int(cdfs[model, symbol + 1]) - start
        output[index] = symbol
        state = np.uint64(frequency) * (
            state >> np.uint64(RANS_PRECISION)
        ) + np.uint64(cumulative - start)
        while state < np.uint64(RANS_LOWER_BOUND):
            if position >= data.size:
                raise ValueError("rANS stream ended before all symbols decoded")
            state = (state << np.uint64(8)) | np.uint64(data[position])
            position += 1
    return output


def _quantized_cdf(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.maximum(probabilities.astype(np.float64), 0.0)
    probabilities /= max(float(probabilities.sum()), 1e-12)
    remaining = RANS_TOTAL - probabilities.size
    if remaining <= 0:
        raise ValueError("rANS precision is too small for the alphabet")
    frequencies = np.floor(probabilities * remaining).astype(np.int32) + 1
    difference = RANS_TOTAL - int(frequencies.sum())
    if difference > 0:
        order = np.argsort(-probabilities)
        for index in range(difference):
            frequencies[order[index % order.size]] += 1
    elif difference < 0:
        order = np.argsort(probabilities)
        for index in order:
            removable = min(int(frequencies[index] - 1), -difference)
            frequencies[index] -= removable
            difference += removable
            if difference == 0:
                break
    cdf = np.empty(probabilities.size + 1, dtype=np.int32)
    cdf[0] = 0
    np.cumsum(frequencies, out=cdf[1:])
    cdf[-1] = RANS_TOTAL
    return cdf


def _lookup_from_cdfs(cdfs: np.ndarray) -> np.ndarray:
    lookup = np.empty((cdfs.shape[0], RANS_TOTAL), dtype=np.int16)
    for model in range(cdfs.shape[0]):
        for symbol in range(cdfs.shape[1] - 1):
            lookup[model, cdfs[model, symbol]:cdfs[model, symbol + 1]] = symbol
    return lookup


def _encode_signed_varints(values: np.ndarray) -> bytes:
    output = bytearray()
    for raw in values.astype(np.int64, copy=False).reshape(-1):
        value = int(raw)
        unsigned = 2 * value if value >= 0 else -2 * value - 1
        while unsigned >= 0x80:
            output.append((unsigned & 0x7F) | 0x80)
            unsigned >>= 7
        output.append(unsigned)
    return bytes(output)


def _decode_signed_varints(data: bytes, count: int) -> np.ndarray:
    values = np.empty(int(count), dtype=np.int32)
    position = 0
    for index in range(int(count)):
        unsigned = 0
        shift = 0
        while True:
            if position >= len(data):
                raise ValueError("compact rANS escape stream is truncated")
            byte = data[position]
            position += 1
            unsigned |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
            if shift > 35:
                raise ValueError("compact rANS escape value is invalid")
        values[index] = unsigned // 2 if unsigned % 2 == 0 else -(unsigned // 2) - 1
    if position != len(data):
        raise ValueError("compact rANS escape stream has trailing bytes")
    return values


def _compact_symbol_indexes(
    values: np.ndarray, core_radius: int
) -> tuple[np.ndarray, np.ndarray]:
    values = values.astype(np.int32, copy=False).reshape(-1)
    radius = int(core_radius)
    in_core = np.abs(values) <= radius
    escape_index = 2 * radius + 1
    symbols = np.where(in_core, values + radius, escape_index).astype(np.int16)
    return symbols, values[~in_core]


def _compact_symbol_indexes_torch(
    values: torch.Tensor, core_radius: int
) -> torch.Tensor:
    radius = int(core_radius)
    escape_index = 2 * radius + 1
    values_long = values.to(torch.long)
    return torch.where(
        values_long.abs() <= radius,
        values_long + radius,
        values_long.new_tensor(escape_index),
    )


def _encode_compact_indexes(
    values: np.ndarray,
    model_indexes: np.ndarray,
    cdfs: np.ndarray,
    core_radius: int,
) -> tuple[bytes, int]:
    symbols, escapes = _compact_symbol_indexes(values, core_radius)
    rans_stream = _encode_indexes(symbols, model_indexes, cdfs)
    escape_stream = _encode_signed_varints(escapes)
    header = struct.pack("<4sI", COMPACT_STREAM_MAGIC, len(rans_stream))
    return header + rans_stream + escape_stream, len(escape_stream)


def _decode_compact_indexes(
    stream: bytes,
    model_indexes: np.ndarray,
    cdfs: np.ndarray,
    lookup: np.ndarray,
    core_radius: int,
) -> np.ndarray:
    header_size = struct.calcsize("<4sI")
    if len(stream) < header_size:
        raise ValueError("compact rANS stream is truncated")
    magic, rans_size = struct.unpack("<4sI", stream[:header_size])
    if magic != COMPACT_STREAM_MAGIC:
        raise ValueError("compact rANS stream has an invalid header")
    rans_end = header_size + int(rans_size)
    if rans_end > len(stream):
        raise ValueError("compact rANS payload is truncated")
    symbols = _decode_indexes(
        stream[header_size:rans_end], model_indexes, cdfs, lookup
    ).astype(np.int32)
    radius = int(core_radius)
    escape_index = 2 * radius + 1
    escape_mask = symbols == escape_index
    values = symbols - radius
    escapes = _decode_signed_varints(
        stream[rans_end:], int(escape_mask.sum())
    )
    values[escape_mask] = escapes
    return values


@lru_cache(maxsize=1)
def gaussian_cdf_bank() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scales = np.geomspace(SCALE_MIN, SCALE_MAX, SCALE_LEVELS).astype(np.float32)
    values = torch.arange(
        Y_RESIDUAL_MIN, Y_RESIDUAL_MAX + 1, dtype=torch.float64
    )
    tables = []
    sqrt_two = math.sqrt(2.0)
    for scale in scales:
        upper = 0.5 * (
            1.0 + torch.erf((values + 0.5) / (float(scale) * sqrt_two))
        )
        lower = 0.5 * (
            1.0 + torch.erf((values - 0.5) / (float(scale) * sqrt_two))
        )
        probabilities = (upper - lower).numpy()
        probabilities[0] += float(lower[0])
        probabilities[-1] += float(1.0 - upper[-1])
        tables.append(_quantized_cdf(probabilities))
    cdfs = np.stack(tables)
    return scales, cdfs, _lookup_from_cdfs(cdfs)


@lru_cache(maxsize=4)
def gaussian_dither_cdf_bank(
    phases: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian CDF bank indexed by scale and subtractive-dither phase."""
    phases = int(phases)
    if phases < 2:
        raise ValueError("dither CDF bank requires at least two phases")
    scales = np.geomspace(SCALE_MIN, SCALE_MAX, SCALE_LEVELS).astype(np.float32)
    values = torch.arange(
        Y_RESIDUAL_MIN, Y_RESIDUAL_MAX + 1, dtype=torch.float64
    )
    offsets = (
        (torch.arange(phases, dtype=torch.float64) + 0.5) / phases - 0.5
    )
    tables = []
    sqrt_two = math.sqrt(2.0)
    for scale in scales:
        for offset in offsets:
            upper = 0.5 * (
                1.0
                + torch.erf(
                    (values + float(offset) + 0.5)
                    / (float(scale) * sqrt_two)
                )
            )
            lower = 0.5 * (
                1.0
                + torch.erf(
                    (values + float(offset) - 0.5)
                    / (float(scale) * sqrt_two)
                )
            )
            probabilities = (upper - lower).numpy()
            probabilities[0] += float(lower[0])
            probabilities[-1] += float(1.0 - upper[-1])
            tables.append(_quantized_cdf(probabilities))
    cdfs = np.stack(tables)
    return scales, cdfs, _lookup_from_cdfs(cdfs)


@lru_cache(maxsize=8)
def gaussian_compact_cdf_bank(
    core_radius: int,
    phases: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian CDFs with a compact core and one shared tail symbol."""
    radius = int(core_radius)
    phases = int(phases)
    if radius < 1 or phases < 1:
        raise ValueError("compact Gaussian CDF parameters are invalid")
    scales = np.geomspace(SCALE_MIN, SCALE_MAX, SCALE_LEVELS).astype(np.float32)
    values = torch.arange(-radius, radius + 1, dtype=torch.float64)
    offsets = (
        torch.zeros(1, dtype=torch.float64)
        if phases == 1
        else (torch.arange(phases, dtype=torch.float64) + 0.5) / phases - 0.5
    )
    tables = []
    sqrt_two = math.sqrt(2.0)
    for scale in scales:
        for offset in offsets:
            upper = 0.5 * (
                1.0
                + torch.erf(
                    (values + float(offset) + 0.5)
                    / (float(scale) * sqrt_two)
                )
            )
            lower = 0.5 * (
                1.0
                + torch.erf(
                    (values + float(offset) - 0.5)
                    / (float(scale) * sqrt_two)
                )
            )
            core = upper - lower
            escape = lower[:1] + (1.0 - upper[-1:])
            probabilities = torch.cat((core, escape)).numpy()
            tables.append(_quantized_cdf(probabilities))
    cdfs = np.stack(tables)
    return scales, cdfs, _lookup_from_cdfs(cdfs)


_TORCH_Y_FREQUENCY_CACHE: dict[tuple[str, int | None], torch.Tensor] = {}
_TORCH_DITHER_FREQUENCY_CACHE: dict[
    tuple[str, int | None, int], torch.Tensor
] = {}
_TORCH_COMPACT_FREQUENCY_CACHE: dict[
    tuple[str, int | None, int, int], torch.Tensor
] = {}


def _gaussian_frequencies_torch(device: torch.device) -> torch.Tensor:
    key = (device.type, device.index)
    frequencies = _TORCH_Y_FREQUENCY_CACHE.get(key)
    if frequencies is None:
        _, cdfs, _ = gaussian_cdf_bank()
        frequencies = torch.from_numpy(np.diff(cdfs, axis=1).astype(np.int64)).to(
            device=device
        )
        _TORCH_Y_FREQUENCY_CACHE[key] = frequencies
    return frequencies


def _gaussian_dither_frequencies_torch(
    device: torch.device, phases: int
) -> torch.Tensor:
    key = (device.type, device.index, int(phases))
    frequencies = _TORCH_DITHER_FREQUENCY_CACHE.get(key)
    if frequencies is None:
        _, cdfs, _ = gaussian_dither_cdf_bank(int(phases))
        frequencies = torch.from_numpy(
            np.diff(cdfs, axis=1).astype(np.int64)
        ).to(device=device)
        _TORCH_DITHER_FREQUENCY_CACHE[key] = frequencies
    return frequencies


def _gaussian_compact_frequencies_torch(
    device: torch.device, core_radius: int, phases: int
) -> torch.Tensor:
    key = (device.type, device.index, int(core_radius), int(phases))
    frequencies = _TORCH_COMPACT_FREQUENCY_CACHE.get(key)
    if frequencies is None:
        _, cdfs, _ = gaussian_compact_cdf_bank(core_radius, phases)
        frequencies = torch.from_numpy(
            np.diff(cdfs, axis=1).astype(np.int64)
        ).to(device=device)
        _TORCH_COMPACT_FREQUENCY_CACHE[key] = frequencies
    return frequencies


def _channel_quant_steps(
    entropy_model: torch.nn.Module, spatial_steps: torch.Tensor
) -> torch.Tensor:
    method = getattr(entropy_model, "effective_quant_steps", None)
    if method is None:
        return spatial_steps
    return method(spatial_steps).to(
        device=spatial_steps.device, dtype=torch.float32
    )


def _z_quant_steps(
    entropy_model: torch.nn.Module, z: torch.Tensor
) -> torch.Tensor:
    method = getattr(entropy_model, "z_quant_steps", None)
    if method is None:
        return torch.ones(
            (1, z.shape[1], 1, 1), device=z.device, dtype=torch.float32
        )
    return method().to(device=z.device, dtype=torch.float32)


def _dither_parameters(
    entropy_model: torch.nn.Module,
) -> tuple[bool, int, int]:
    enabled = bool(getattr(entropy_model, "universal_dither_enabled", False))
    phases = int(getattr(entropy_model, "dither_phases", 16))
    seed = int(getattr(entropy_model, "dither_seed", 17))
    return enabled, phases, seed


def _mean_centered_quantization(entropy_model: torch.nn.Module) -> bool:
    """Whether y symbols are residuals around the decoded hyperprior mean."""
    return bool(getattr(entropy_model, "mean_centered_quantization", False))


def _scale_indexes(scales: torch.Tensor) -> np.ndarray:
    log_min = math.log(SCALE_MIN)
    multiplier = (SCALE_LEVELS - 1) / (math.log(SCALE_MAX) - log_min)
    indexes = torch.round((torch.log(scales.clamp(SCALE_MIN, SCALE_MAX)) - log_min) * multiplier)
    return indexes.clamp(0, SCALE_LEVELS - 1).to(torch.int16).cpu().numpy().reshape(-1)


def _scale_indexes_torch(scales: torch.Tensor) -> torch.Tensor:
    """Torch equivalent of `_scale_indexes` for coder-aligned rate training."""
    log_min = math.log(SCALE_MIN)
    multiplier = (SCALE_LEVELS - 1) / (math.log(SCALE_MAX) - log_min)
    indexes = torch.round(
        (torch.log(scales.clamp(SCALE_MIN, SCALE_MAX)) - log_min) * multiplier
    )
    return indexes.clamp(0, SCALE_LEVELS - 1).to(torch.long)


def _quantized_frequencies_torch(probabilities: torch.Tensor) -> torch.Tensor:
    """Match `_quantized_cdf` without moving a training tensor to the CPU."""
    probabilities = probabilities.double().clamp_min(0.0)
    probabilities = probabilities / probabilities.sum().clamp_min(1e-12)
    remaining = RANS_TOTAL - probabilities.numel()
    if remaining <= 0:
        raise ValueError("rANS precision is too small for the alphabet")
    frequencies = torch.floor(probabilities * remaining).to(torch.long) + 1
    difference = RANS_TOTAL - frequencies.sum()
    order = torch.argsort(probabilities, descending=True)
    additions = (
        torch.arange(probabilities.numel(), device=probabilities.device)
        < difference
    ).to(torch.long)
    increments = torch.zeros_like(frequencies)
    increments.scatter_(0, order, additions)
    return frequencies + increments


def _quantized_frequency_rows_torch(
    probabilities: torch.Tensor,
) -> torch.Tensor:
    """Vectorized `_quantized_frequencies_torch` for channel-wise PMFs."""
    if probabilities.dim() != 2:
        raise ValueError("channel-wise probabilities must have shape [C, S]")
    probabilities = probabilities.double().clamp_min(0.0)
    probabilities = probabilities / probabilities.sum(
        dim=1, keepdim=True
    ).clamp_min(1e-12)
    remaining = RANS_TOTAL - probabilities.shape[1]
    if remaining <= 0:
        raise ValueError("rANS precision is too small for the alphabet")
    frequencies = torch.floor(probabilities * remaining).to(torch.long) + 1
    difference = RANS_TOTAL - frequencies.sum(dim=1, keepdim=True)
    order = torch.argsort(probabilities, dim=1, descending=True)
    additions = torch.arange(
        probabilities.shape[1], device=probabilities.device
    ).reshape(1, -1) < difference
    increments = torch.zeros_like(frequencies)
    increments.scatter_(1, order, additions.to(torch.long))
    return frequencies + increments


def _factorized_z_frequencies_torch(
    entropy_bottleneck: torch.nn.Module,
) -> torch.Tensor:
    """Build exact 12-bit z frequency tables used by the rANS stream."""
    device = next(entropy_bottleneck.parameters()).device
    values = torch.arange(Z_MIN, Z_MAX + 1, device=device, dtype=torch.float32)
    probability_method = getattr(entropy_bottleneck, "symbol_probabilities", None)
    if probability_method is not None:
        with torch.autocast(device_type=device.type, enabled=False):
            probabilities = probability_method(values)
        return _quantized_frequency_rows_torch(probabilities)
    with torch.autocast(device_type=device.type, enabled=False):
        lower = torch.sigmoid(
            entropy_bottleneck._cdf_logits(values[:, None] - 0.5)
        ).flatten()
        upper = torch.sigmoid(
            entropy_bottleneck._cdf_logits(values[:, None] + 0.5)
        ).flatten()
        probabilities = (upper - lower).double()
        probabilities = torch.cat((
            (probabilities[:1] + lower[:1].double()),
            probabilities[1:-1],
            (probabilities[-1:] + (1.0 - upper[-1:]).double()),
        ))
        return _quantized_frequencies_torch(probabilities).unsqueeze(0)


def _factorized_z_cdf(entropy_bottleneck: torch.nn.Module) -> np.ndarray:
    with torch.no_grad():
        frequencies = _factorized_z_frequencies_torch(
            entropy_bottleneck
        ).cpu().numpy().astype(np.int32, copy=False)
    cdfs = np.zeros(
        (frequencies.shape[0], frequencies.shape[1] + 1), dtype=np.int32
    )
    np.cumsum(frequencies, axis=1, out=cdfs[:, 1:])
    cdfs[:, -1] = RANS_TOTAL
    return cdfs


def _factorized_z_dither_frequencies_torch(
    entropy_bottleneck: torch.nn.Module,
    phases: int,
    quant_steps: torch.Tensor | None = None,
    core_radius: int | None = None,
) -> torch.Tensor:
    """Build z frequency rows indexed by channel and dither phase."""
    phases = int(phases)
    if phases < 1:
        raise ValueError("z CDF bank requires at least one phase")
    device = next(entropy_bottleneck.parameters()).device
    radius = None if core_radius is None else int(core_radius)
    values = torch.arange(
        Z_MIN if radius is None else -radius,
        (Z_MAX if radius is None else radius) + 1,
        device=device,
        dtype=torch.float32,
    )
    offsets = (
        torch.zeros(1, device=device, dtype=torch.float32)
        if phases == 1
        else (
            (torch.arange(phases, device=device, dtype=torch.float32) + 0.5)
            / float(phases)
            - 0.5
        )
    )
    quantized_probability_method = getattr(
        entropy_bottleneck, "quantized_symbol_probabilities", None
    )
    if quant_steps is None:
        channels = int(getattr(entropy_bottleneck, "channels", 1))
        quant_steps = torch.ones(
            (1, channels, 1, 1), device=device, dtype=torch.float32
        )
    phase_probabilities = []
    with torch.autocast(device_type=device.type, enabled=False):
        for offset in offsets:
            if quantized_probability_method is not None:
                probabilities = quantized_probability_method(
                    values,
                    quant_steps,
                    offset=float(offset),
                    escape_tails=radius is not None,
                )
            else:
                if radius is not None or not torch.allclose(
                    quant_steps, torch.ones_like(quant_steps)
                ):
                    raise ValueError(
                        "compact or stepped z coding requires a channel-wise "
                        "entropy bottleneck"
                    )
                shifted = values + offset
                lower = torch.sigmoid(
                    entropy_bottleneck._cdf_logits(shifted[:, None] - 0.5)
                ).flatten()
                upper = torch.sigmoid(
                    entropy_bottleneck._cdf_logits(shifted[:, None] + 0.5)
                ).flatten()
                probabilities = (upper - lower).double()
                probabilities = torch.cat((
                    probabilities[:1] + lower[:1].double(),
                    probabilities[1:-1],
                    probabilities[-1:] + (1.0 - upper[-1:].double()),
                )).unsqueeze(0)
            phase_probabilities.append(probabilities)
    # Row order is channel-major, then phase, matching the model indexes below.
    stacked = torch.stack(phase_probabilities, dim=1)
    return _quantized_frequency_rows_torch(
        stacked.reshape(-1, stacked.shape[-1])
    )


def _factorized_z_dither_cdf(
    entropy_bottleneck: torch.nn.Module,
    phases: int,
    quant_steps: torch.Tensor | None = None,
    core_radius: int | None = None,
) -> np.ndarray:
    with torch.no_grad():
        frequencies = _factorized_z_dither_frequencies_torch(
            entropy_bottleneck,
            phases,
            quant_steps=quant_steps,
            core_radius=core_radius,
        ).cpu().numpy().astype(np.int32, copy=False)
    cdfs = np.zeros(
        (frequencies.shape[0], frequencies.shape[1] + 1), dtype=np.int32
    )
    np.cumsum(frequencies, axis=1, out=cdfs[:, 1:])
    cdfs[:, -1] = RANS_TOTAL
    return cdfs


def _z_model_indexes(
    shape: Sequence[int], model_count: int
) -> np.ndarray:
    """Map flattened NCHW hyper symbols to their channel CDF index."""
    b, channels, h, w = map(int, shape)
    if model_count == 1:
        return np.zeros(b * channels * h * w, dtype=np.int16)
    if model_count != channels:
        raise ValueError(
            f"z CDF count {model_count} does not match z channels {channels}"
        )
    return np.broadcast_to(
        np.arange(channels, dtype=np.int16).reshape(1, channels, 1, 1),
        (b, channels, h, w),
    ).reshape(-1)


def _z_model_indexes_torch(
    shape: Sequence[int], model_count: int, device: torch.device
) -> torch.Tensor:
    b, channels, h, w = map(int, shape)
    if model_count == 1:
        return torch.zeros(b * channels * h * w, device=device, dtype=torch.long)
    if model_count != channels:
        raise ValueError(
            f"z CDF count {model_count} does not match z channels {channels}"
        )
    return torch.arange(channels, device=device).reshape(
        1, channels, 1, 1
    ).expand(b, channels, h, w).reshape(-1)


def _z_dither_model_indexes_torch(
    shape: Sequence[int],
    base_model_count: int,
    phases: int,
    phase_indexes: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    base = _z_model_indexes_torch(shape, base_model_count, device).reshape(
        tuple(map(int, shape))
    )
    return (base * int(phases) + phase_indexes.to(device)).reshape(-1)


def _z_dither_model_indexes(
    shape: Sequence[int],
    base_model_count: int,
    phases: int,
    phase_indexes: torch.Tensor,
) -> np.ndarray:
    base = _z_model_indexes(shape, base_model_count).reshape(
        tuple(map(int, shape))
    )
    phase_array = phase_indexes.detach().cpu().numpy().astype(np.int16)
    return (base * int(phases) + phase_array).astype(
        np.int16, copy=False
    ).reshape(-1)


def _encode_indexes(
    symbols: np.ndarray, model_indexes: np.ndarray, cdfs: np.ndarray
) -> bytes:
    starts = cdfs[model_indexes, symbols].astype(np.int32, copy=False)
    frequencies = (
        cdfs[model_indexes, symbols + 1] - starts
    ).astype(np.int32, copy=False)
    return _rans_encode(starts, frequencies).tobytes()


def _decode_indexes(
    stream: bytes,
    model_indexes: np.ndarray,
    cdfs: np.ndarray,
    lookup: np.ndarray,
) -> np.ndarray:
    data = np.frombuffer(stream, dtype=np.uint8)
    return _rans_decode(data, model_indexes, cdfs, lookup)


def _hyper_analysis(
    entropy_model: torch.nn.Module,
    y: torch.Tensor,
) -> torch.Tensor:
    method = getattr(entropy_model, "hyper_analysis", None)
    return method(y) if method is not None else entropy_model.hyper_encoder(y)


def _hyper_parameters(
    entropy_model: torch.nn.Module,
    z_hat: torch.Tensor,
    target_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    method = getattr(entropy_model, "decode_parameters", None)
    if method is not None:
        return method(z_hat, target_size)
    params = entropy_model.hyper_decoder(z_hat)
    scales, means = torch.chunk(params, 2, dim=1)
    if scales.shape[-2:] != target_size:
        scales = torch.nn.functional.interpolate(
            scales, size=target_size, mode="nearest"
        )
        means = torch.nn.functional.interpolate(
            means, size=target_size, mode="nearest"
        )
    return scales.float().abs().clamp_min(1e-6), means.float()


class ConditionalRansCodec:
    """Real bitstream codec for the learned scale hyperprior."""

    codec_name = "conditional-rans-v1"

    @staticmethod
    def _mask_array(
        y: torch.Tensor,
        saliency: torch.Tensor,
        config: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor | None,
    ) -> np.ndarray:
        if hot_mask is None:
            sal = resize_importance_to_latent(saliency, y.shape)
            return _build_hot_mask(sal, config)
        if hot_mask.dim() == 3:
            hot_mask = hot_mask.unsqueeze(1)
        if hot_mask.shape[0] != y.shape[0] or hot_mask.shape[1] != 1:
            raise ValueError("hot mask must have shape [B, 1, H, W]")
        if hot_mask.shape[-2:] != y.shape[-2:]:
            hot_mask = torch.nn.functional.interpolate(
                hot_mask.float(), size=y.shape[-2:], mode="nearest"
            )
        return (hot_mask >= 0.5).detach().cpu().numpy().astype(np.bool_)

    @staticmethod
    def rate_bits(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor,
        exact_forward: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Coder-aligned differentiable rate for unified task quantization."""
        config.validate()
        b, channels, h, w = y.shape
        if hot_mask.dim() == 3:
            hot_mask = hot_mask.unsqueeze(1)
        if hot_mask.shape[-2:] != (h, w):
            hot_mask = torch.nn.functional.interpolate(
                hot_mask.float(), size=(h, w), mode="nearest"
            )
        if hot_mask.shape != (b, 1, h, w):
            raise ValueError("hot mask must have shape [B, 1, H, W]")
        mask = (hot_mask >= 0.5).expand(b, channels, h, w)
        spatial_steps = torch.where(
            mask,
            y.new_tensor(float(config.hot_quant_step)),
            y.new_tensor(float(config.cold_quant_step)),
        )
        steps = _channel_quant_steps(entropy_model, spatial_steps)

        dither_enabled, dither_phases, dither_seed = _dither_parameters(
            entropy_model
        )
        mean_centered = _mean_centered_quantization(entropy_model)
        z_dither_seed = int(
            getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)
        )
        z = _hyper_analysis(entropy_model, y)
        z_steps = _z_quant_steps(entropy_model, z)
        z_phase_indexes = None
        if dither_enabled:
            z_integer, _, z_phase_indexes = dithered_symbols(
                z.float(),
                z_steps,
                phases=dither_phases,
                seed=z_dither_seed,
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
        if (
            entropy_model.training
            and torch.is_grad_enabled()
            and bool(getattr(entropy_model, "soft_quantizer_enabled", False))
        ):
            amplitude = float(
                getattr(entropy_model, "noise_amplitude", z.new_tensor(1.0)).item()
            )
            z_hat = (
                z
                + torch.empty_like(z).uniform_(-0.5, 0.5)
                * z_steps
                * amplitude
            )
        else:
            z_hat = z_deployment_hat
        scales, means = _hyper_parameters(entropy_model, z_hat, (h, w))

        phase_indexes = None
        if dither_enabled:
            symbols, _, phase_indexes = dithered_symbols(
                y.float() - means if mean_centered else y.float(),
                steps,
                phases=dither_phases,
                seed=dither_seed,
            )
            centers = torch.zeros_like(symbols) if mean_centered else torch.round(
                means / steps
            )
        else:
            symbols = torch.round(
                (y.float() - means if mean_centered else y.float()) / steps
            )
            centers = torch.zeros_like(symbols) if mean_centered else torch.round(
                means / steps
            )
        if config.base_symbol_mode == "bounded":
            hot_lo, hot_hi = _signed_bounds(config.hot_bits)
            cold_lo, cold_hi = _signed_bounds(config.cold_bits)
            lows = torch.where(mask, hot_lo, cold_lo)
            highs = torch.where(mask, hot_hi, cold_hi)
            symbols = symbols.clamp(lows, highs)
            centers = centers.clamp(hot_lo, hot_hi)
        residual_values = symbols.to(torch.long) - centers.to(torch.long)
        model_indexes = _scale_indexes_torch(scales / steps)
        phase_count = dither_phases if dither_enabled else 1
        if dither_enabled:
            assert phase_indexes is not None
            model_indexes = model_indexes * dither_phases + phase_indexes
        if config.rans_compact_alphabet:
            residual_indexes = _compact_symbol_indexes_torch(
                residual_values, config.rans_y_core_radius
            )
            frequency_bank = _gaussian_compact_frequencies_torch(
                y.device, config.rans_y_core_radius, phase_count
            )
            with torch.no_grad():
                escaped = residual_values[
                    residual_values.abs() > config.rans_y_core_radius
                ].detach().cpu().numpy()
                y_escape_bits = y.new_tensor(
                    8.0 * len(_encode_signed_varints(escaped))
                )
        else:
            residual_indexes = residual_values - Y_RESIDUAL_MIN
            if (
                residual_indexes.min() < 0
                or residual_indexes.max() >= Y_SYMBOLS
            ):
                raise ValueError(
                    "conditional residual is outside the rANS alphabet; increase "
                    "the quantization step or constrain the latent transform"
                )
            frequency_bank = (
                _gaussian_dither_frequencies_torch(y.device, dither_phases)
                if dither_enabled
                else _gaussian_frequencies_torch(y.device)
            )
            y_escape_bits = y.new_zeros(())
        exact_y_frequencies = frequency_bank[
            model_indexes.reshape(-1), residual_indexes.reshape(-1)
        ].double()
        exact_y_bit_map = -torch.log2(
            exact_y_frequencies / RANS_TOTAL
        ).reshape(b, channels, h, w)
        exact_y_channel_bits = exact_y_bit_map.sum(dim=(0, 2, 3)).float()
        exact_y_bits = exact_y_channel_bits.sum() + y_escape_bits

        with torch.autocast(device_type=y.device.type, enabled=False):
            half_step = 0.5 * steps.float()
            upper = (y_hat.float() + half_step - means) / scales
            lower = (y_hat.float() - half_step - means) / scales
            probability = 0.5 * (
                torch.erf(upper / math.sqrt(2.0))
                - torch.erf(lower / math.sqrt(2.0))
            )
            y_proxy_bit_map = -torch.log2(probability.clamp_min(1e-9))
            y_proxy_channel_bits = y_proxy_bit_map.sum(dim=(0, 2, 3))
            y_proxy_bits = y_proxy_channel_bits.sum()
        y_bits = (
            y_proxy_bits + (exact_y_bits - y_proxy_bits.detach())
            if exact_forward else y_proxy_bits
        )
        y_channel_bits = (
            y_proxy_channel_bits
            + (exact_y_channel_bits - y_proxy_channel_bits.detach())
            if exact_forward else y_proxy_channel_bits
        )

        z_proxy_bits = -torch.log2(
            entropy_model.entropy_bottleneck._likelihood(
                z_hat, quant_steps=z_steps
            )
        ).sum()
        with torch.no_grad():
            if config.rans_compact_alphabet:
                z_phase_count = dither_phases if dither_enabled else 1
                z_frequencies = _factorized_z_dither_frequencies_torch(
                    entropy_model.entropy_bottleneck,
                    z_phase_count,
                    quant_steps=z_steps,
                    core_radius=config.rans_z_core_radius,
                )
                base_model_count = z_frequencies.shape[0] // z_phase_count
                if dither_enabled:
                    assert z_phase_indexes is not None
                    z_models = _z_dither_model_indexes_torch(
                        z_integer.shape,
                        base_model_count,
                        dither_phases,
                        z_phase_indexes,
                        y.device,
                    )
                else:
                    z_models = _z_model_indexes_torch(
                        z_integer.shape, base_model_count, y.device
                    )
                z_symbols = _compact_symbol_indexes_torch(
                    z_integer, config.rans_z_core_radius
                ).reshape(-1)
                escaped = z_integer[
                    z_integer.abs() > config.rans_z_core_radius
                ].detach().cpu().numpy()
                z_escape_bits = z.new_tensor(
                    8.0 * len(_encode_signed_varints(escaped))
                )
            elif dither_enabled:
                assert z_phase_indexes is not None
                z_frequencies = _factorized_z_dither_frequencies_torch(
                    entropy_model.entropy_bottleneck,
                    dither_phases,
                    quant_steps=z_steps,
                )
                base_model_count = z_frequencies.shape[0] // dither_phases
                z_models = _z_dither_model_indexes_torch(
                    z_integer.shape,
                    base_model_count,
                    dither_phases,
                    z_phase_indexes,
                    y.device,
                )
            else:
                z_frequencies = _factorized_z_frequencies_torch(
                    entropy_model.entropy_bottleneck
                )
                z_models = _z_model_indexes_torch(
                    z_integer.shape, z_frequencies.shape[0], y.device
                )
            if not config.rans_compact_alphabet:
                z_symbols = (z_integer.to(torch.long) - Z_MIN).reshape(-1)
                z_escape_bits = z.new_zeros(())
            exact_z_bits = -torch.log2(
                z_frequencies[z_models, z_symbols].double() / RANS_TOTAL
            ).sum().float() + z_escape_bits
        z_bits = (
            z_proxy_bits + (exact_z_bits - z_proxy_bits.detach())
            if exact_forward else z_proxy_bits
        )
        return {
            "y_bits": y_bits,
            "z_bits": z_bits,
            "probability_bits": y_bits + z_bits,
            "exact_y_bits": exact_y_bits.detach(),
            "y_channel_bits": y_channel_bits,
            "exact_y_channel_bits": exact_y_channel_bits.detach(),
            "exact_z_bits": exact_z_bits,
            "exact_probability_bits": exact_y_bits.detach() + exact_z_bits,
            "nonzero_symbol_ratio": (
                residual_values.ne(0).float().mean().detach()
            ),
            "nonzero_symbol_channel_ratio": (
                residual_values.ne(0).float().mean(dim=(0, 2, 3)).detach()
            ),
        }

    @staticmethod
    @torch.no_grad()
    def encode(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        saliency: torch.Tensor,
        config: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor | None = None,
        include_mask: bool = True,
    ) -> tuple[list[bytes], list[bytes], tuple[int, ...], dict[str, Any]]:
        config.validate()
        started = time.perf_counter()
        device = next(entropy_model.parameters()).device
        y_device = y.to(device=device, dtype=torch.float32)
        dither_enabled, dither_phases, dither_seed = _dither_parameters(
            entropy_model
        )
        mean_centered = _mean_centered_quantization(entropy_model)
        z_dither_seed = int(
            getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)
        )
        z = _hyper_analysis(entropy_model, y_device)
        z_steps = _z_quant_steps(entropy_model, z)
        z_phase_indexes = None
        if dither_enabled:
            z_quant, _, z_phase_indexes = dithered_symbols(
                z,
                z_steps,
                phases=dither_phases,
                seed=z_dither_seed,
            )
            z_quant = z_quant.clamp(Z_MIN, Z_MAX).to(torch.int16)
            z_offsets, _ = deterministic_dither(
                z.shape,
                phases=dither_phases,
                seed=z_dither_seed,
                device=device,
                dtype=torch.float32,
            )
            z_hat = (z_quant.float() + z_offsets) * z_steps
        else:
            z_quant = torch.round(z / z_steps).clamp(
                Z_MIN, Z_MAX
            ).to(torch.int16)
            z_hat = z_quant.float() * z_steps
        scales, means = _hyper_parameters(
            entropy_model, z_hat, y_device.shape[-2:]
        )

        mask_spatial = (
            ConditionalRansCodec._mask_array(
                y_device, saliency, config, hot_mask
            )
            if include_mask
            else np.zeros(
                (y_device.shape[0], 1, *y_device.shape[-2:]),
                dtype=np.bool_,
            )
        )
        mask_flat = mask_spatial.reshape(-1)
        if include_mask:
            mask_bytes = np.packbits(
                mask_flat.astype(np.uint8), bitorder="little"
            ).tobytes()
            mask_stream = _compress_stream(mask_bytes, config)
        else:
            mask_stream = b""
        mask = torch.from_numpy(mask_spatial).to(device=device).expand_as(y_device)
        spatial_steps = torch.where(
            mask,
            torch.as_tensor(config.hot_quant_step, device=device),
            torch.as_tensor(config.cold_quant_step, device=device),
        )
        steps = _channel_quant_steps(entropy_model, spatial_steps)
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        phase_indexes = None
        if dither_enabled:
            quantized, _, phase_indexes = dithered_symbols(
                y_device - means if mean_centered else y_device,
                steps,
                phases=dither_phases,
                seed=dither_seed,
            )
            centers = torch.zeros_like(quantized) if mean_centered else torch.round(
                means / steps
            )
        else:
            quantized = torch.round(
                (y_device - means if mean_centered else y_device) / steps
            )
            centers = torch.zeros_like(quantized) if mean_centered else torch.round(
                means / steps
            )
        if config.base_symbol_mode == "bounded":
            lows = torch.where(mask, hot_lo, cold_lo)
            highs = torch.where(mask, hot_hi, cold_hi)
            quantized = quantized.clamp(lows, highs)
            centers = centers.clamp(hot_lo, hot_hi)
        quantized = quantized.to(torch.int16)
        centers = centers.to(torch.int16)
        residuals = quantized - centers

        phase_count = dither_phases if dither_enabled else 1
        if dither_enabled:
            assert phase_indexes is not None
            scale_models = _scale_indexes_torch(scales / steps)
            y_models = (
                scale_models * dither_phases + phase_indexes
            ).to(torch.int16).cpu().numpy().reshape(-1)
        else:
            y_models = _scale_indexes(scales / steps)
        residual_values = residuals.cpu().numpy().reshape(-1).astype(np.int16)
        if config.rans_compact_alphabet:
            _, y_cdfs, _ = gaussian_compact_cdf_bank(
                config.rans_y_core_radius, phase_count
            )
            y_symbols, _ = _compact_symbol_indexes(
                residual_values, config.rans_y_core_radius
            )
            y_stream, y_escape_bytes = _encode_compact_indexes(
                residual_values,
                y_models,
                y_cdfs,
                config.rans_y_core_radius,
            )
        else:
            if (
                residuals.min() < Y_RESIDUAL_MIN
                or residuals.max() > Y_RESIDUAL_MAX
            ):
                raise ValueError(
                    "conditional residual is outside the rANS alphabet"
                )
            if dither_enabled:
                _, y_cdfs, _ = gaussian_dither_cdf_bank(dither_phases)
            else:
                _, y_cdfs, _ = gaussian_cdf_bank()
            y_symbols = residual_values - Y_RESIDUAL_MIN
            y_stream = _encode_indexes(y_symbols, y_models, y_cdfs)
            y_escape_bytes = 0

        z_phase_count = dither_phases if dither_enabled else 1
        if config.rans_compact_alphabet:
            z_cdfs = _factorized_z_dither_cdf(
                entropy_model.entropy_bottleneck,
                z_phase_count,
                quant_steps=z_steps,
                core_radius=config.rans_z_core_radius,
            )
            base_model_count = z_cdfs.shape[0] // z_phase_count
            if dither_enabled:
                assert z_phase_indexes is not None
                z_models = _z_dither_model_indexes(
                    z_quant.shape,
                    base_model_count,
                    dither_phases,
                    z_phase_indexes,
                )
            else:
                z_models = _z_model_indexes(
                    z_quant.shape, base_model_count
                )
            z_values = z_quant.cpu().numpy().reshape(-1).astype(np.int16)
            z_symbols, _ = _compact_symbol_indexes(
                z_values, config.rans_z_core_radius
            )
            z_stream, z_escape_bytes = _encode_compact_indexes(
                z_values,
                z_models,
                z_cdfs,
                config.rans_z_core_radius,
            )
        elif dither_enabled:
            assert z_phase_indexes is not None
            z_cdfs = _factorized_z_dither_cdf(
                entropy_model.entropy_bottleneck,
                dither_phases,
                quant_steps=z_steps,
            )
            z_models = _z_dither_model_indexes(
                z_quant.shape,
                z_cdfs.shape[0] // dither_phases,
                dither_phases,
                z_phase_indexes,
            )
            z_symbols = (
                z_quant.cpu().numpy().reshape(-1).astype(np.int16) - Z_MIN
            )
            z_stream = _encode_indexes(z_symbols, z_models, z_cdfs)
            z_escape_bytes = 0
        else:
            z_cdfs = _factorized_z_cdf(entropy_model.entropy_bottleneck)
            z_models = _z_model_indexes(z_quant.shape, z_cdfs.shape[0])
            z_symbols = (
                z_quant.cpu().numpy().reshape(-1).astype(np.int16) - Z_MIN
            )
            z_stream = _encode_indexes(z_symbols, z_models, z_cdfs)
            z_escape_bytes = 0

        y_frequency = y_cdfs[y_models, y_symbols + 1] - y_cdfs[y_models, y_symbols]
        y_channel_probability_bits = np.sum(
            -np.log2(
                y_frequency.astype(np.float64).reshape(
                    y_device.shape[0],
                    y_device.shape[1],
                    y_device.shape[2],
                    y_device.shape[3],
                )
                / RANS_TOTAL
            ),
            axis=(0, 2, 3),
        )
        z_frequency = (
            z_cdfs[z_models, z_symbols + 1] - z_cdfs[z_models, z_symbols]
        )
        probability_bits = float(
            np.sum(-np.log2(y_frequency.astype(np.float64) / RANS_TOTAL))
            + np.sum(-np.log2(z_frequency.astype(np.float64) / RANS_TOTAL))
            + 8.0 * (y_escape_bytes + z_escape_bytes)
        )
        coded_bytes = len(mask_stream) + len(y_stream) + len(z_stream)
        stats = {
            "codec": ConditionalRansCodec.codec_name,
            "hot_bits": config.hot_bits,
            "cold_bits": config.cold_bits,
            "base_symbol_mode": config.base_symbol_mode,
            "hot_threshold": config.hot_threshold,
            "hot_ratio_target": config.hot_ratio,
            "hot_ratio": float(mask_flat.mean()) if mask_flat.size else 0.0,
            "hot_quant_step": config.hot_quant_step,
            "cold_quant_step": config.cold_quant_step,
            "mask_entropy_codec": config.entropy_codec,
            "entropy_codec": ConditionalRansCodec.codec_name,
            "entropy_level": config.entropy_level,
            "zlib_level": config.zlib_level,
            "cdf_precision": RANS_PRECISION,
            "universal_dither": dither_enabled,
            "mean_centered_quantization": mean_centered,
            "dither_phases": dither_phases if dither_enabled else 0,
            "dither_seed": dither_seed if dither_enabled else 0,
            "z_dither_seed": z_dither_seed if dither_enabled else 0,
            "rans_compact_alphabet": config.rans_compact_alphabet,
            "rans_y_core_radius": config.rans_y_core_radius,
            "rans_z_core_radius": config.rans_z_core_radius,
            "rans_y_escape_bytes": y_escape_bytes,
            "rans_z_escape_bytes": z_escape_bytes,
            "channel_quant_step_min": float(
                _channel_quant_steps(
                    entropy_model,
                    torch.ones(
                        (1, 1, 1, 1), device=device, dtype=torch.float32
                    ),
                ).min().item()
            ),
            "channel_quant_step_max": float(
                _channel_quant_steps(
                    entropy_model,
                    torch.ones(
                        (1, 1, 1, 1), device=device, dtype=torch.float32
                    ),
                ).max().item()
            ),
            "z_quant_step_min": float(z_steps.min().item()),
            "z_quant_step_max": float(z_steps.max().item()),
            "probability_bits": probability_bits,
            "y_channel_probability_bits": (
                y_channel_probability_bits.tolist()
            ),
            "probability_bytes": probability_bits / 8.0,
            "coded_bytes": coded_bytes,
            "model_stream_bytes": len(y_stream) + len(z_stream),
            "mask_stream_bytes": len(mask_stream),
            "rate_gap": coded_bytes / max(probability_bits / 8.0 + len(mask_stream), 1.0),
            "entropy_encode_seconds": time.perf_counter() - started,
        }
        y_streams = [mask_stream, y_stream] if include_mask else [y_stream]
        return y_streams, [z_stream], tuple(z_quant.shape), stats

    @staticmethod
    @torch.no_grad()
    def decode(
        entropy_model: torch.nn.Module,
        y_streams: Sequence[bytes],
        z_streams: Sequence[bytes],
        y_shape: Sequence[int],
        z_shape: Sequence[int],
        config: NonUniformQuantizationConfig,
        device: torch.device | str,
        include_mask: bool = True,
    ) -> torch.Tensor:
        expected_y_streams = 2 if include_mask else 1
        if len(y_streams) != expected_y_streams or len(z_streams) != 1:
            raise ValueError("conditional-rANS stream counts are invalid")
        b, c, h, w = map(int, y_shape)
        zb, zc, zh, zw = map(int, z_shape)
        model_device = next(entropy_model.parameters()).device

        dither_enabled, dither_phases, dither_seed = _dither_parameters(
            entropy_model
        )
        mean_centered = _mean_centered_quantization(entropy_model)
        z_dither_seed = int(
            getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)
        )
        z_steps = _z_quant_steps(
            entropy_model,
            torch.empty(
                (zb, zc, zh, zw), device=model_device, dtype=torch.float32
            ),
        )
        if dither_enabled:
            z_offsets, z_phase_indexes = deterministic_dither(
                (zb, zc, zh, zw),
                phases=dither_phases,
                seed=z_dither_seed,
                device=model_device,
                dtype=torch.float32,
            )
        else:
            z_offsets = None
            z_phase_indexes = None
        z_phase_count = dither_phases if dither_enabled else 1
        if config.rans_compact_alphabet:
            z_cdfs = _factorized_z_dither_cdf(
                entropy_model.entropy_bottleneck,
                z_phase_count,
                quant_steps=z_steps,
                core_radius=config.rans_z_core_radius,
            )
            base_model_count = z_cdfs.shape[0] // z_phase_count
            if dither_enabled:
                assert z_phase_indexes is not None
                z_models = _z_dither_model_indexes(
                    (zb, zc, zh, zw),
                    base_model_count,
                    dither_phases,
                    z_phase_indexes,
                )
            else:
                z_models = _z_model_indexes(
                    (zb, zc, zh, zw), base_model_count
                )
        elif dither_enabled:
            assert z_phase_indexes is not None
            z_cdfs = _factorized_z_dither_cdf(
                entropy_model.entropy_bottleneck,
                dither_phases,
                quant_steps=z_steps,
            )
            z_models = _z_dither_model_indexes(
                (zb, zc, zh, zw),
                z_cdfs.shape[0] // dither_phases,
                dither_phases,
                z_phase_indexes,
            )
        else:
            z_cdfs = _factorized_z_cdf(entropy_model.entropy_bottleneck)
            z_models = _z_model_indexes(
                (zb, zc, zh, zw), z_cdfs.shape[0]
            )
        z_lookup = _lookup_from_cdfs(z_cdfs)
        if config.rans_compact_alphabet:
            z_values = _decode_compact_indexes(
                z_streams[0],
                z_models,
                z_cdfs,
                z_lookup,
                config.rans_z_core_radius,
            )
            z_quant = z_values.astype(np.int16).reshape(zb, zc, zh, zw)
        else:
            z_symbols = _decode_indexes(
                z_streams[0], z_models, z_cdfs, z_lookup
            )
            z_quant = (
                z_symbols.astype(np.int16) + Z_MIN
            ).reshape(zb, zc, zh, zw)
        z_hat = torch.from_numpy(z_quant).to(model_device, dtype=torch.float32)
        if z_offsets is not None:
            z_hat = z_hat + z_offsets
        z_hat = z_hat * z_steps
        scales, means = _hyper_parameters(entropy_model, z_hat, (h, w))

        if include_mask:
            mask_raw = _decompress_stream(y_streams[0], config)
            mask_bits = np.unpackbits(
                np.frombuffer(mask_raw, dtype=np.uint8),
                bitorder="little",
                count=b * h * w,
            ).astype(np.bool_)
            mask_spatial = mask_bits.reshape(b, 1, h, w)
            y_stream = y_streams[1]
        else:
            mask_spatial = np.zeros((b, 1, h, w), dtype=np.bool_)
            y_stream = y_streams[0]
        mask = torch.from_numpy(mask_spatial).to(model_device).expand(b, c, h, w)
        spatial_steps = torch.where(
            mask,
            torch.as_tensor(config.hot_quant_step, device=model_device),
            torch.as_tensor(config.cold_quant_step, device=model_device),
        )
        steps = _channel_quant_steps(entropy_model, spatial_steps)
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        if dither_enabled:
            offsets, phase_indexes = deterministic_dither(
                (b, c, h, w),
                phases=dither_phases,
                seed=dither_seed,
                device=model_device,
                dtype=torch.float32,
            )
            centers = torch.zeros_like(means) if mean_centered else torch.round(
                means / steps
            )
        else:
            offsets = None
            phase_indexes = None
            centers = torch.zeros_like(means) if mean_centered else torch.round(
                means / steps
            )
        if config.base_symbol_mode == "bounded":
            centers = centers.clamp(hot_lo, hot_hi)
        centers = centers.to(torch.int16)
        phase_count = dither_phases if dither_enabled else 1
        if dither_enabled:
            assert phase_indexes is not None
            scale_models = _scale_indexes_torch(scales / steps)
            y_models = (
                scale_models * dither_phases + phase_indexes
            ).to(torch.int16).cpu().numpy().reshape(-1)
        else:
            y_models = _scale_indexes(scales / steps)
        if config.rans_compact_alphabet:
            _, y_cdfs, y_lookup = gaussian_compact_cdf_bank(
                config.rans_y_core_radius, phase_count
            )
            residual_values = _decode_compact_indexes(
                y_stream,
                y_models,
                y_cdfs,
                y_lookup,
                config.rans_y_core_radius,
            )
            residuals = torch.from_numpy(
                residual_values.reshape(b, c, h, w)
            ).to(model_device)
        else:
            if dither_enabled:
                _, y_cdfs, y_lookup = gaussian_dither_cdf_bank(dither_phases)
            else:
                _, y_cdfs, y_lookup = gaussian_cdf_bank()
            y_symbols = _decode_indexes(
                y_stream, y_models, y_cdfs, y_lookup
            )
            residuals = torch.from_numpy(
                y_symbols.astype(np.int16).reshape(b, c, h, w)
                + Y_RESIDUAL_MIN
            ).to(model_device)
        quantized = residuals + centers
        if config.base_symbol_mode == "bounded":
            lows = torch.where(mask, hot_lo, cold_lo)
            highs = torch.where(mask, hot_hi, cold_hi)
            quantized = quantized.clamp(lows, highs)
        if dither_enabled:
            assert offsets is not None
            reconstruction = (quantized.float() + offsets) * steps
        else:
            reconstruction = quantized.float() * steps
        if mean_centered:
            reconstruction = means + reconstruction
        return reconstruction.to(device)


class UniformConditionalRansCodec:
    """Mask-free rANS backend for a uniformly quantized Hyperprior latent."""

    codec_name = "conditional-rans-v5-uniform"

    @staticmethod
    def rate_bits(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        exact_forward: bool = True,
    ) -> dict[str, torch.Tensor]:
        cold_mask = torch.zeros(
            y.shape[0], 1, *y.shape[-2:], device=y.device, dtype=torch.bool
        )
        return ConditionalRansCodec.rate_bits(
            entropy_model,
            y,
            y_hat,
            config,
            hot_mask=cold_mask,
            exact_forward=exact_forward,
        )

    @staticmethod
    @torch.no_grad()
    def encode(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        config: NonUniformQuantizationConfig,
    ) -> tuple[list[bytes], list[bytes], tuple[int, ...], dict[str, Any]]:
        cold_mask = torch.zeros(
            y.shape[0], 1, *y.shape[-2:], device=y.device, dtype=torch.bool
        )
        streams = ConditionalRansCodec.encode(
            entropy_model,
            y,
            cold_mask.float(),
            config,
            hot_mask=cold_mask,
            include_mask=False,
        )
        y_streams, z_streams, hyper_shape, stats = streams
        stats["codec"] = UniformConditionalRansCodec.codec_name
        stats["entropy_codec"] = UniformConditionalRansCodec.codec_name
        stats["mask_stream_bytes"] = 0
        stats["coded_bytes"] = sum(map(len, y_streams + z_streams))
        return y_streams, z_streams, hyper_shape, stats

    @staticmethod
    @torch.no_grad()
    def decode(
        entropy_model: torch.nn.Module,
        y_streams: Sequence[bytes],
        z_streams: Sequence[bytes],
        y_shape: Sequence[int],
        z_shape: Sequence[int],
        config: NonUniformQuantizationConfig,
        device: torch.device | str,
    ) -> torch.Tensor:
        return ConditionalRansCodec.decode(
            entropy_model,
            y_streams,
            z_streams,
            y_shape,
            z_shape,
            config,
            device,
            include_mask=False,
        )


class SparseConditionalRansCodec:
    """V4 codec: dense global base symbols plus budgeted detail symbols only."""

    codec_name = "conditional-rans-v2-sparse"

    @staticmethod
    def rate_bits(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        base_channels: int,
        hot_mask: torch.Tensor,
        chroma_channels: int = 0,
    ) -> dict[str, torch.Tensor]:
        """Estimate rate with the exact discrete model used by this coder.

        The returned forward value uses quantized rANS frequencies, rounded
        means, scale-table indexes, symbol clipping, and sparse detail support.
        Its gradient is taken from the corresponding continuous Gaussian
        likelihood, which keeps entropy-model training differentiable.
        """
        config.validate()
        b, channels, h, w = y.shape
        base_channels = int(base_channels)
        chroma_channels = int(chroma_channels)
        structural_channels = base_channels - chroma_channels
        if not 0 < base_channels < channels:
            raise ValueError("base_channels must split base and detail latents")
        if chroma_channels < 0 or structural_channels <= 0:
            raise ValueError("chroma_channels must leave structural base channels")
        if hot_mask.dim() == 3:
            hot_mask = hot_mask.unsqueeze(1)
        if hot_mask.shape[-2:] != (h, w):
            hot_mask = torch.nn.functional.interpolate(
                hot_mask.float(), size=(h, w), mode="nearest"
            )
        if hot_mask.shape != (b, 1, h, w):
            raise ValueError("hot mask must have shape [B, 1, H, W]")
        detail_mask = (hot_mask >= 0.5).expand(
            b, channels - base_channels, h, w
        )

        y_coded = torch.cat((
            y[:, :base_channels],
            y[:, base_channels:] * detail_mask,
        ), dim=1)
        z = _hyper_analysis(entropy_model, y_coded)
        z_integer = torch.round(z).clamp(Z_MIN, Z_MAX)
        z_hat = z + (z_integer - z).detach()
        scales, means = _hyper_parameters(
            entropy_model, z_hat, (h, w)
        )

        frequency_bank = _gaussian_frequencies_torch(y.device)

        def group_rate(
            source: torch.Tensor,
            reconstructed: torch.Tensor,
            group_means: torch.Tensor,
            group_scales: torch.Tensor,
            step: float,
            bits: int,
            selection: torch.Tensor | None = None,
            bounded: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            lo, hi = _signed_bounds(bits)
            symbols = torch.round(source.float() / float(step))
            centers = torch.round(group_means / float(step))
            if bounded:
                symbols = symbols.clamp(lo, hi)
                centers = centers.clamp(lo, hi)
            residual_indexes = (
                symbols.to(torch.long) - centers.to(torch.long) - Y_RESIDUAL_MIN
            )
            model_indexes = _scale_indexes_torch(group_scales / float(step))
            if selection is not None:
                residual_indexes = residual_indexes[selection]
                model_indexes = model_indexes[selection]
                reconstructed = reconstructed[selection]
                group_means = group_means[selection]
                group_scales = group_scales[selection]
            if residual_indexes.numel() == 0:
                zero = y.new_zeros((), dtype=torch.float32)
                return zero, zero
            if (
                residual_indexes.min() < 0
                or residual_indexes.max() >= frequency_bank.shape[1]
            ):
                raise ValueError(
                    "conditional residual is outside the rANS alphabet; "
                    "reduce latent_gain_max or increase the quantization step"
                )
            exact_frequencies = frequency_bank[
                model_indexes.reshape(-1), residual_indexes.reshape(-1)
            ].double()
            exact_bits = -torch.log2(exact_frequencies / RANS_TOTAL).sum().float()

            half_step = 0.5 * float(step)
            upper = (reconstructed.float() + half_step - group_means) / group_scales
            lower = (reconstructed.float() - half_step - group_means) / group_scales
            sqrt_two = math.sqrt(2.0)
            probability = 0.5 * (
                torch.erf(upper / sqrt_two) - torch.erf(lower / sqrt_two)
            )
            proxy_bits = -torch.log2(probability.clamp_min(1e-9)).sum()
            matched_bits = proxy_bits + (exact_bits - proxy_bits.detach())
            return matched_bits, exact_bits.detach()

        y_bits = y.new_zeros((), dtype=torch.float32)
        exact_y_bits = y_bits.detach()
        structural_bits, structural_exact = group_rate(
            y_coded[:, :structural_channels],
            y_hat[:, :structural_channels],
            means[:, :structural_channels],
            scales[:, :structural_channels],
            config.cold_quant_step,
            config.cold_bits,
            bounded=config.base_symbol_mode == "bounded",
        )
        y_bits = y_bits + structural_bits
        exact_y_bits = exact_y_bits + structural_exact

        if chroma_channels:
            chroma_start = structural_channels
            chroma_end = base_channels
            chroma_bits = int(getattr(config, "chroma_bits", config.cold_bits))
            chroma_step = float(getattr(
                config, "chroma_quant_step", config.cold_quant_step
            ))
            color_bits, color_exact = group_rate(
                y_coded[:, chroma_start:chroma_end],
                y_hat[:, chroma_start:chroma_end],
                means[:, chroma_start:chroma_end],
                scales[:, chroma_start:chroma_end],
                chroma_step,
                chroma_bits,
            )
            y_bits = y_bits + color_bits
            exact_y_bits = exact_y_bits + color_exact

        detail_bits, detail_exact = group_rate(
            y_coded[:, base_channels:],
            y_hat[:, base_channels:],
            means[:, base_channels:],
            scales[:, base_channels:],
            config.hot_quant_step,
            config.hot_bits,
            detail_mask,
        )
        y_bits = y_bits + detail_bits
        exact_y_bits = exact_y_bits + detail_exact

        z_proxy_likelihood = entropy_model.entropy_bottleneck._likelihood(z_hat)
        z_proxy_bits = -torch.log2(z_proxy_likelihood).sum()
        with torch.no_grad():
            z_frequencies = _factorized_z_frequencies_torch(
                entropy_model.entropy_bottleneck
            )
            z_indexes = (z_integer.to(torch.long) - Z_MIN).reshape(-1)
            z_models = _z_model_indexes_torch(
                z_integer.shape, z_frequencies.shape[0], y.device
            )
            exact_z_bits = -torch.log2(
                z_frequencies[z_models, z_indexes].double() / RANS_TOTAL
            ).sum().float()
        z_bits = z_proxy_bits + (exact_z_bits - z_proxy_bits.detach())
        return {
            "y_bits": y_bits,
            "z_bits": z_bits,
            "probability_bits": y_bits + z_bits,
            "exact_y_bits": exact_y_bits,
            "exact_z_bits": exact_z_bits,
            "exact_probability_bits": exact_y_bits + exact_z_bits,
        }

    @staticmethod
    def _mask_array(
        y: torch.Tensor,
        saliency: torch.Tensor,
        config: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor | None,
    ) -> np.ndarray:
        if hot_mask is None:
            sal = resize_importance_to_latent(saliency, y.shape)
            return _build_hot_mask(sal, config)
        if hot_mask.dim() == 3:
            hot_mask = hot_mask.unsqueeze(1)
        if hot_mask.shape[0] != y.shape[0]:
            raise ValueError("hot mask batch size must match latent batch size")
        if hot_mask.shape[-2:] != y.shape[-2:]:
            hot_mask = torch.nn.functional.interpolate(
                hot_mask.float(), size=y.shape[-2:], mode="nearest"
            )
        if hot_mask.shape[1] != 1:
            raise ValueError("hot mask must have one spatial channel")
        return (hot_mask >= 0.5).detach().cpu().numpy().astype(np.bool_)

    @staticmethod
    @torch.no_grad()
    def encode(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        saliency: torch.Tensor,
        config: NonUniformQuantizationConfig,
        base_channels: int,
        hot_mask: torch.Tensor | None = None,
        chroma_channels: int = 0,
    ) -> tuple[list[bytes], list[bytes], tuple[int, ...], dict[str, Any]]:
        config.validate()
        started = time.perf_counter()
        device = next(entropy_model.parameters()).device
        y_device = y.to(device=device, dtype=torch.float32)
        b, channels, h, w = y_device.shape
        base_channels = int(base_channels)
        chroma_channels = int(chroma_channels)
        structural_channels = base_channels - chroma_channels
        if not 0 < base_channels < channels:
            raise ValueError("base_channels must split base and detail latents")
        if chroma_channels < 0 or structural_channels <= 0:
            raise ValueError("chroma_channels must leave structural base channels")

        mask_spatial = SparseConditionalRansCodec._mask_array(
            y_device, saliency, config, hot_mask
        )
        mask_flat = mask_spatial.reshape(-1)
        mask_stream = _compress_stream(
            np.packbits(mask_flat.astype(np.uint8), bitorder="little").tobytes(),
            config,
        )
        mask_tensor = torch.from_numpy(mask_spatial).to(device=device)
        detail_mask = mask_tensor.expand(
            b, channels - base_channels, h, w
        )

        # The hyperprior sees exactly the latent that can be reconstructed:
        # detail values outside the transmitted budget are identically zero.
        y_coded = torch.cat(
            (
                y_device[:, :base_channels],
                y_device[:, base_channels:] * detail_mask,
            ),
            dim=1,
        )
        z = _hyper_analysis(entropy_model, y_coded)
        z_quant = torch.round(z).clamp(Z_MIN, Z_MAX).to(torch.int16)
        scales, means = _hyper_parameters(
            entropy_model, z_quant.float(), (h, w)
        )

        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        chroma_lo, chroma_hi = _signed_bounds(config.chroma_bits)
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        structural_values = torch.round(
            y_coded[:, :structural_channels] / config.cold_quant_step
        )
        if config.base_symbol_mode == "bounded":
            structural_values = structural_values.clamp(cold_lo, cold_hi)
        structural_values = structural_values.to(torch.int16)
        chroma_values = torch.round(
            y_coded[:, structural_channels:base_channels]
            / config.chroma_quant_step
        ).clamp(chroma_lo, chroma_hi).to(torch.int16)
        detail_values = torch.round(
            y_coded[:, base_channels:] / config.hot_quant_step
        ).clamp(hot_lo, hot_hi).to(torch.int16)
        structural_centers = torch.round(
            means[:, :structural_channels] / config.cold_quant_step
        )
        if config.base_symbol_mode == "bounded":
            structural_centers = structural_centers.clamp(cold_lo, cold_hi)
        structural_centers = structural_centers.to(torch.int16)
        chroma_centers = torch.round(
            means[:, structural_channels:base_channels]
            / config.chroma_quant_step
        ).clamp(chroma_lo, chroma_hi).to(torch.int16)
        detail_centers = torch.round(
            means[:, base_channels:] / config.hot_quant_step
        ).clamp(hot_lo, hot_hi).to(torch.int16)

        structural_residuals = (
            structural_values - structural_centers
        ).reshape(-1)
        chroma_residuals = (chroma_values - chroma_centers).reshape(-1)
        detail_residuals = (detail_values - detail_centers)[detail_mask]
        residual_groups = (
            structural_residuals,
            chroma_residuals,
            detail_residuals,
        )
        residuals = torch.cat(residual_groups)
        if residuals.numel() and (
            residuals.min() < Y_RESIDUAL_MIN
            or residuals.max() > Y_RESIDUAL_MAX
        ):
            raise ValueError("conditional residual is outside the rANS alphabet")

        structural_models = _scale_indexes(
            scales[:, :structural_channels] / config.cold_quant_step
        )
        chroma_models = _scale_indexes(
            scales[:, structural_channels:base_channels]
            / config.chroma_quant_step
        )
        detail_models_full = torch.from_numpy(_scale_indexes(
            scales[:, base_channels:] / config.hot_quant_step
        )).reshape(b, channels - base_channels, h, w)
        detail_models = detail_models_full[detail_mask.cpu()].numpy()
        y_models = np.concatenate((
            structural_models, chroma_models, detail_models
        )).astype(
            np.int16, copy=False
        )
        y_symbols = (
            residuals.cpu().numpy().astype(np.int16, copy=False)
            - Y_RESIDUAL_MIN
        )
        _, y_cdfs, _ = gaussian_cdf_bank()
        if config.layered_streams:
            if chroma_channels:
                encoded_residual_groups = residual_groups
                model_groups = (
                    structural_models,
                    chroma_models,
                    detail_models,
                )
            else:
                encoded_residual_groups = (
                    structural_residuals,
                    detail_residuals,
                )
                model_groups = (structural_models, detail_models)
            coded_groups = []
            for group_residuals, group_models in zip(
                encoded_residual_groups, model_groups
            ):
                group_symbols = (
                    group_residuals.cpu().numpy().astype(
                        np.int16, copy=False
                    )
                    - Y_RESIDUAL_MIN
                )
                coded_groups.append(
                    _encode_indexes(group_symbols, group_models, y_cdfs)
                )
            y_streams = [mask_stream, *coded_groups]
        else:
            y_streams = [
                mask_stream,
                _encode_indexes(y_symbols, y_models, y_cdfs),
            ]

        z_cdfs = _factorized_z_cdf(entropy_model.entropy_bottleneck)
        z_symbols = z_quant.cpu().numpy().reshape(-1).astype(np.int16) - Z_MIN
        z_models = _z_model_indexes(z_quant.shape, z_cdfs.shape[0])
        z_stream = _encode_indexes(z_symbols, z_models, z_cdfs)

        y_frequency = y_cdfs[y_models, y_symbols + 1] - y_cdfs[y_models, y_symbols]
        z_frequency = (
            z_cdfs[z_models, z_symbols + 1] - z_cdfs[z_models, z_symbols]
        )
        probability_bits = float(
            np.sum(-np.log2(y_frequency.astype(np.float64) / RANS_TOTAL))
            + np.sum(-np.log2(z_frequency.astype(np.float64) / RANS_TOTAL))
        )
        coded_bytes = sum(len(stream) for stream in y_streams) + len(z_stream)
        total_positions = max(mask_flat.size, 1)
        stats = {
            "codec": SparseConditionalRansCodec.codec_name,
            "hot_bits": config.hot_bits,
            "cold_bits": config.cold_bits,
            "base_symbol_mode": config.base_symbol_mode,
            "chroma_bits": config.chroma_bits,
            "hot_threshold": config.hot_threshold,
            "hot_ratio_target": config.hot_ratio,
            "hot_ratio": float(mask_flat.mean()) if mask_flat.size else 0.0,
            "hot_quant_step": config.hot_quant_step,
            "cold_quant_step": config.cold_quant_step,
            "chroma_quant_step": config.chroma_quant_step,
            "base_channels": base_channels,
            "structural_channels": structural_channels,
            "chroma_channels": chroma_channels,
            "detail_channels_packed": channels - base_channels,
            "base_symbols": int(
                structural_values.numel() + chroma_values.numel()
            ),
            "chroma_symbols": int(chroma_values.numel()),
            "detail_symbols": int(detail_residuals.numel()),
            "omitted_detail_symbols": int(
                detail_values.numel() - detail_residuals.numel()
            ),
            "mask_positions": int(mask_flat.sum()),
            "total_positions": int(total_positions),
            "mask_entropy_codec": config.entropy_codec,
            "entropy_codec": SparseConditionalRansCodec.codec_name,
            "entropy_level": config.entropy_level,
            "zlib_level": config.zlib_level,
            "layered_streams": config.layered_streams,
            "cdf_precision": RANS_PRECISION,
            "probability_bits": probability_bits,
            "probability_bytes": probability_bits / 8.0,
            "coded_bytes": coded_bytes,
            "model_stream_bytes": (
                sum(len(stream) for stream in y_streams[1:]) + len(z_stream)
            ),
            "mask_stream_bytes": len(mask_stream),
            "structural_stream_bytes": (
                len(y_streams[1]) if config.layered_streams else None
            ),
            "chroma_stream_bytes": (
                len(y_streams[2])
                if config.layered_streams and chroma_channels else None
            ),
            "enhancement_stream_bytes": (
                (
                    len(y_streams[3]) if chroma_channels else len(y_streams[2])
                )
                if config.layered_streams else None
            ),
            "rate_gap": coded_bytes / max(
                probability_bits / 8.0 + len(mask_stream), 1.0
            ),
            "entropy_encode_seconds": time.perf_counter() - started,
        }
        return y_streams, [z_stream], tuple(z_quant.shape), stats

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
        chroma_channels: int = 0,
    ) -> torch.Tensor:
        if len(y_streams) not in {2, 3, 4} or len(z_streams) != 1:
            raise ValueError("sparse conditional-rANS stream counts are invalid")
        b, channels, h, w = map(int, y_shape)
        zb, zc, zh, zw = map(int, z_shape)
        base_channels = int(base_channels)
        chroma_channels = int(chroma_channels)
        structural_channels = base_channels - chroma_channels
        if not 0 < base_channels < channels:
            raise ValueError("base_channels must split base and detail latents")
        if chroma_channels < 0 or structural_channels <= 0:
            raise ValueError("chroma_channels must leave structural base channels")
        if len(y_streams) == 3 and chroma_channels:
            raise ValueError("three sparse streams require chroma_channels=0")
        model_device = next(entropy_model.parameters()).device

        z_cdfs = _factorized_z_cdf(entropy_model.entropy_bottleneck)
        z_lookup = _lookup_from_cdfs(z_cdfs)
        z_models = _z_model_indexes(
            (zb, zc, zh, zw), z_cdfs.shape[0]
        )
        z_symbols = _decode_indexes(z_streams[0], z_models, z_cdfs, z_lookup)
        z_quant = (z_symbols.astype(np.int16) + Z_MIN).reshape(zb, zc, zh, zw)
        scales, means = _hyper_parameters(
            entropy_model,
            torch.from_numpy(z_quant).to(model_device, dtype=torch.float32),
            (h, w),
        )

        mask_raw = _decompress_stream(y_streams[0], config)
        mask_bits = np.unpackbits(
            np.frombuffer(mask_raw, dtype=np.uint8),
            bitorder="little",
            count=b * h * w,
        ).astype(np.bool_)
        mask_spatial = mask_bits.reshape(b, 1, h, w)
        detail_mask = torch.from_numpy(mask_spatial).expand(
            b, channels - base_channels, h, w
        )

        structural_models = _scale_indexes(
            scales[:, :structural_channels] / config.cold_quant_step
        )
        chroma_models = _scale_indexes(
            scales[:, structural_channels:base_channels]
            / config.chroma_quant_step
        )
        detail_models_full = torch.from_numpy(_scale_indexes(
            scales[:, base_channels:] / config.hot_quant_step
        )).reshape(b, channels - base_channels, h, w)
        detail_models = detail_models_full[detail_mask].numpy()
        y_models = np.concatenate((
            structural_models, chroma_models, detail_models
        )).astype(
            np.int16, copy=False
        )
        _, y_cdfs, y_lookup = gaussian_cdf_bank()
        if len(y_streams) in {3, 4}:
            models_by_stream = (
                (structural_models, chroma_models, detail_models)
                if len(y_streams) == 4
                else (structural_models, detail_models)
            )
            symbol_groups = [
                _decode_indexes(stream, models, y_cdfs, y_lookup).astype(
                    np.int16
                ) + Y_RESIDUAL_MIN
                for stream, models in zip(
                    y_streams[1:],
                    models_by_stream,
                )
            ]
            if len(y_streams) == 3:
                y_symbols = np.concatenate(
                    (symbol_groups[0], np.zeros(0, dtype=np.int16), symbol_groups[1])
                )
            else:
                y_symbols = np.concatenate(symbol_groups)
        else:
            y_symbols = _decode_indexes(
                y_streams[1], y_models, y_cdfs, y_lookup
            ).astype(np.int16) + Y_RESIDUAL_MIN

        structural_count = b * structural_channels * h * w
        chroma_count = b * chroma_channels * h * w
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        chroma_lo, chroma_hi = _signed_bounds(config.chroma_bits)
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        structural_centers = torch.round(
            means[:, :structural_channels] / config.cold_quant_step
        )
        if config.base_symbol_mode == "bounded":
            structural_centers = structural_centers.clamp(cold_lo, cold_hi)
        structural_centers = structural_centers.to(torch.int16).cpu().reshape(-1)
        chroma_centers = torch.round(
            means[:, structural_channels:base_channels]
            / config.chroma_quant_step
        ).clamp(chroma_lo, chroma_hi).to(torch.int16).cpu().reshape(-1)
        detail_centers = torch.round(
            means[:, base_channels:] / config.hot_quant_step
        ).clamp(hot_lo, hot_hi).to(torch.int16).cpu()

        structural_residuals = torch.from_numpy(y_symbols[:structural_count])
        structural_values = structural_residuals + structural_centers
        if config.base_symbol_mode == "bounded":
            structural_values = structural_values.clamp(cold_lo, cold_hi)
        structural_values = structural_values.reshape(
            b, structural_channels, h, w
        )
        chroma_start = structural_count
        chroma_end = chroma_start + chroma_count
        chroma_residuals = torch.from_numpy(y_symbols[chroma_start:chroma_end])
        chroma_values = (chroma_residuals + chroma_centers).clamp(
            chroma_lo, chroma_hi
        ).reshape(b, chroma_channels, h, w)
        detail_values = torch.zeros(
            b, channels - base_channels, h, w, dtype=torch.int16
        )
        selected_residuals = torch.from_numpy(y_symbols[chroma_end:])
        detail_values[detail_mask] = (
            selected_residuals + detail_centers[detail_mask]
        ).clamp(hot_lo, hot_hi)

        latent = torch.cat(
            (
                structural_values.float() * config.cold_quant_step,
                chroma_values.float() * config.chroma_quant_step,
                detail_values.float() * config.hot_quant_step,
            ),
            dim=1,
        )
        return latent.to(device)
