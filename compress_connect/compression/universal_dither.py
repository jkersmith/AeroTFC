"""Deterministic subtractive dither for train/deployment-aligned quantization."""

from __future__ import annotations

from collections.abc import Sequence

import torch


_LCG_MODULUS = 2_147_483_647
_LCG_MULTIPLIER = 1_103_515_245
_LCG_INCREMENT = 12_345


def deterministic_dither(
    shape: Sequence[int],
    *,
    phases: int,
    seed: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return reproducible offsets in (-0.5, 0.5) and their phase indexes."""
    phases = int(phases)
    if phases < 2:
        raise ValueError("universal dither requires at least two phases")
    count = 1
    for dimension in shape:
        count *= int(dimension)
    indexes = torch.arange(count, device=device, dtype=torch.int64)
    states = (
        indexes * _LCG_MULTIPLIER
        + (int(seed) % _LCG_MODULUS)
        + _LCG_INCREMENT
    ).remainder(_LCG_MODULUS)
    phase_indexes = torch.div(
        states * phases,
        _LCG_MODULUS,
        rounding_mode="floor",
    ).clamp_(0, phases - 1)
    offsets = (
        (phase_indexes.to(torch.float64) + 0.5) / float(phases) - 0.5
    ).to(dtype=dtype)
    target_shape = tuple(int(value) for value in shape)
    return offsets.reshape(target_shape), phase_indexes.reshape(target_shape)


def dithered_symbols(
    values: torch.Tensor,
    steps: torch.Tensor,
    *,
    phases: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize to integer symbols and reconstruct with subtractive dither."""
    offsets, phase_indexes = deterministic_dither(
        values.shape,
        phases=phases,
        seed=seed,
        device=values.device,
        dtype=values.dtype,
    )
    symbols = torch.round(values / steps - offsets)
    reconstruction = (symbols + offsets) * steps
    return symbols, reconstruction, phase_indexes
