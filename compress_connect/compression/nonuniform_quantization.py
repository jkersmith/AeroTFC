"""Non-uniform latent quantization for SDRF-Net.

Hot spatial positions selected by task saliency are quantized with INT8.
Cold positions are quantized with low-bit signed integers and bit-packed.

Two rate-control mechanisms are supported:

* `hot_threshold`: absolute saliency threshold.
* `hot_ratio`: exact top-k spatial hot ratio, preferred when a target bit-rate
  is required because it prevents SaliencyNet calibration drift from turning
  the entire image into hot regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover - exercised by the explicit error path
    zstd = None


@dataclass(frozen=True)
class NonUniformQuantizationConfig:
    hot_bits: int = 8
    cold_bits: int = 4
    chroma_bits: int = 4
    hot_threshold: float = 0.5
    hot_ratio: float | None = None
    hot_quant_step: float = 1.0
    cold_quant_step: float = 1.0
    chroma_quant_step: float = 8.0
    entropy_codec: str = "zlib"
    entropy_level: int = 1
    zlib_level: int = 6
    layered_streams: bool = False
    base_symbol_mode: str = "bounded"
    rans_compact_alphabet: bool = False
    rans_y_core_radius: int = 31
    rans_z_core_radius: int = 15

    def validate(self) -> None:
        if self.hot_bits != 8:
            raise ValueError("current implementation supports hot_bits=8")
        if self.base_symbol_mode not in {"bounded", "entropy"}:
            raise ValueError("base_symbol_mode must be 'bounded' or 'entropy'")
        if self.base_symbol_mode == "bounded" and self.cold_bits not in (2, 4):
            raise ValueError("bounded base symbols support cold_bits=2 or 4")
        if self.base_symbol_mode == "entropy" and self.cold_bits not in (2, 4, 8):
            raise ValueError("entropy base symbols support cold_bits=2, 4, or 8")
        if self.chroma_bits not in (2, 4, 8):
            raise ValueError("current implementation supports chroma_bits=2, 4, or 8")
        if not 0.0 <= self.hot_threshold <= 1.0:
            raise ValueError("hot_threshold must be in [0, 1]")
        if self.hot_ratio is not None and not 0.0 <= self.hot_ratio <= 1.0:
            raise ValueError("hot_ratio must be in [0, 1]")
        if (
            self.hot_quant_step <= 0
            or self.cold_quant_step <= 0
            or self.chroma_quant_step <= 0
        ):
            raise ValueError("quantization steps must be positive")
        if self.entropy_codec not in {"zlib", "zstd"}:
            raise ValueError("entropy_codec must be 'zlib' or 'zstd'")
        if self.entropy_codec == "zstd" and zstd is None:
            raise RuntimeError(
                "entropy_codec=zstd requires the 'zstandard' package"
            )
        if not -5 <= self.entropy_level <= 22:
            raise ValueError("entropy_level must be in [-5, 22]")
        if self.rans_compact_alphabet:
            if not 1 <= self.rans_y_core_radius <= 126:
                raise ValueError("rans_y_core_radius must be in [1, 126]")
            if not 1 <= self.rans_z_core_radius <= 126:
                raise ValueError("rans_z_core_radius must be in [1, 126]")


def _compress_stream(data: bytes, config: NonUniformQuantizationConfig) -> bytes:
    if config.entropy_codec == "zstd":
        assert zstd is not None
        return zstd.ZstdCompressor(level=config.entropy_level).compress(data)
    return zlib.compress(data, level=config.zlib_level)


def _decompress_stream(data: bytes, config: NonUniformQuantizationConfig) -> bytes:
    if config.entropy_codec == "zstd":
        assert zstd is not None
        return zstd.ZstdDecompressor().decompress(data)
    return zlib.decompress(data)


def resize_importance_to_latent(
    importance: torch.Tensor,
    latent_shape: Sequence[int],
) -> torch.Tensor:
    """Resize `[B, 1, h, w]` importance to `[B, 1, H_lat, W_lat]`."""
    h, w = int(latent_shape[-2]), int(latent_shape[-1])
    if importance.dim() == 3:
        importance = importance.unsqueeze(1)
    if importance.shape[-2:] != (h, w):
        importance = F.interpolate(
            importance.float(), size=(h, w), mode="bilinear",
            align_corners=False
        )
    return importance.float().clamp(0.0, 1.0)


def _signed_bounds(bits: int) -> tuple[int, int]:
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def _pack_signed(values: np.ndarray, bits: int) -> bytes:
    """Pack signed low-bit values into little-endian bit fields."""
    if values.size == 0:
        return b""
    lo, hi = _signed_bounds(bits)
    clipped = np.clip(values.astype(np.int16), lo, hi)
    symbols = (clipped & ((1 << bits) - 1)).astype(np.uint8)
    per_byte = 8 // bits
    pad = (-symbols.size) % per_byte
    if pad:
        symbols = np.concatenate([symbols, np.zeros(pad, dtype=np.uint8)])
    packed = np.zeros(symbols.size // per_byte, dtype=np.uint8)
    for i in range(per_byte):
        packed |= symbols[i::per_byte] << (i * bits)
    return packed.tobytes()


def _unpack_signed(data: bytes, count: int, bits: int) -> np.ndarray:
    """Unpack little-endian signed low-bit values into int8."""
    if count == 0:
        return np.zeros(0, dtype=np.int8)
    packed = np.frombuffer(data, dtype=np.uint8)
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    symbols = np.empty(packed.size * per_byte, dtype=np.uint8)
    for i in range(per_byte):
        symbols[i::per_byte] = (packed >> (i * bits)) & mask
    symbols = symbols[:count].astype(np.int8)
    sign = 1 << (bits - 1)
    signed = np.where(symbols >= sign, symbols - (1 << bits), symbols)
    return signed.astype(np.int8)


def _build_hot_mask(
    saliency: torch.Tensor,
    config: NonUniformQuantizationConfig,
) -> np.ndarray:
    """Build a spatial hot mask from threshold or exact top-k ratio."""
    return build_hot_mask(saliency, config).detach().cpu().numpy().astype(np.bool_)


def build_hot_mask(
    saliency: torch.Tensor,
    config: NonUniformQuantizationConfig,
    eligible_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select at most the hot budget, optionally inside an eligible region."""
    if saliency.dim() == 3:
        saliency = saliency.unsqueeze(1)
    if saliency.dim() != 4 or saliency.shape[1] != 1:
        raise ValueError("saliency must have shape [B, 1, H, W]")
    if eligible_mask is None:
        eligible = torch.ones_like(saliency, dtype=torch.bool)
    else:
        if eligible_mask.dim() == 3:
            eligible_mask = eligible_mask.unsqueeze(1)
        if eligible_mask.dim() != 4 or eligible_mask.shape[1] != 1:
            raise ValueError("eligible_mask must have shape [B, 1, H, W]")
        if eligible_mask.shape[-2:] != saliency.shape[-2:]:
            eligible_mask = F.interpolate(
                eligible_mask.float(), size=saliency.shape[-2:], mode="nearest"
            )
        if eligible_mask.shape[0] == 1 and saliency.shape[0] > 1:
            eligible_mask = eligible_mask.expand(
                saliency.shape[0], -1, -1, -1
            )
        elif eligible_mask.shape[0] != saliency.shape[0]:
            raise ValueError(
                "eligible_mask batch size must match saliency batch size"
            )
        eligible = eligible_mask >= 0.5
    if config.hot_ratio is None:
        return (saliency >= config.hot_threshold) & eligible

    b, _, h, w = saliency.shape
    flat = saliency.reshape(b, -1)
    ratio = float(config.hot_ratio)
    k = int(round(ratio * h * w))
    if ratio > 0.0:
        k = max(1, k)
    mask = torch.zeros_like(flat, dtype=torch.bool)
    if k <= 0:
        return mask.reshape(b, 1, h, w)
    flat_eligible = eligible.reshape(b, -1)
    for index in range(b):
        candidates = flat_eligible[index].nonzero(as_tuple=False).flatten()
        count = min(k, int(candidates.numel()))
        if count <= 0:
            continue
        if count == int(candidates.numel()):
            chosen = candidates
        else:
            chosen = candidates[
                torch.topk(
                    flat[index, candidates],
                    k=count,
                    largest=True,
                    sorted=False,
                ).indices
            ]
        mask[index, chosen] = True
    return mask.reshape(b, 1, h, w)


class NonUniformLatentCodec:
    """Encode/decode latent tensors with saliency-guided bit allocation."""

    @staticmethod
    def encode(
        y: torch.Tensor,
        saliency: torch.Tensor,
        config: NonUniformQuantizationConfig | None = None,
    ) -> tuple[list[bytes], dict]:
        config = config or NonUniformQuantizationConfig()
        config.validate()

        if y.dim() != 4:
            raise ValueError("latent y must have shape [B, C, H, W]")
        b, c, h, w = y.shape
        sal = resize_importance_to_latent(saliency, y.shape)
        if sal.shape[0] != b:
            if sal.shape[0] == 1:
                sal = sal.expand(b, -1, -1, -1)
            else:
                raise ValueError("saliency batch size must match latent batch size")

        mask_spatial = _build_hot_mask(sal, config)
        mask_flat = mask_spatial.reshape(-1)
        mask_bytes = np.packbits(mask_flat.astype(np.uint8), bitorder="little").tobytes()

        y_cpu = y.detach().cpu()
        mask_bc = torch.from_numpy(mask_spatial).to(torch.bool).expand(b, c, h, w)
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)

        hot_values = torch.round(y_cpu[mask_bc] / config.hot_quant_step)
        hot_values = hot_values.clamp(hot_lo, hot_hi).to(torch.int8).numpy()
        cold_values = torch.round(y_cpu[~mask_bc] / config.cold_quant_step)
        cold_values = cold_values.clamp(cold_lo, cold_hi).to(torch.int8).numpy()

        hot_bytes = hot_values.tobytes()
        cold_bytes = _pack_signed(cold_values, config.cold_bits)
        entropy_started = time.perf_counter()
        streams = [
            _compress_stream(mask_bytes, config),
            _compress_stream(hot_bytes, config),
            _compress_stream(cold_bytes, config),
        ]
        entropy_seconds = time.perf_counter() - entropy_started

        total_positions = int(b * h * w)
        hot_positions = int(mask_flat.sum())
        cold_positions = total_positions - hot_positions
        raw_uniform_bytes = int(b * c * h * w)
        raw_nonuniform_bytes = (
            len(mask_bytes)
            + hot_values.size
            + (cold_values.size * config.cold_bits + 7) // 8
        )
        stats = {
            "codec": (
                f"nonuniform-int{config.hot_bits}-int{config.cold_bits}-"
                f"{config.entropy_codec}"
            ),
            "hot_bits": config.hot_bits,
            "cold_bits": config.cold_bits,
            "hot_threshold": config.hot_threshold,
            "hot_ratio_target": config.hot_ratio,
            "hot_ratio": hot_positions / max(total_positions, 1),
            "hot_positions": hot_positions,
            "cold_positions": cold_positions,
            "hot_quant_step": config.hot_quant_step,
            "cold_quant_step": config.cold_quant_step,
            "entropy_codec": config.entropy_codec,
            "entropy_level": config.entropy_level,
            "entropy_encode_seconds": entropy_seconds,
            "raw_uniform_bytes": raw_uniform_bytes,
            "raw_nonuniform_bytes": raw_nonuniform_bytes,
            "coded_bytes": sum(len(s) for s in streams),
        }
        return streams, stats

    @staticmethod
    def decode(
        streams: Sequence[bytes],
        shape: Sequence[int],
        device: torch.device | str = "cpu",
        config: NonUniformQuantizationConfig | None = None,
    ) -> torch.Tensor:
        config = config or NonUniformQuantizationConfig()
        config.validate()

        if len(shape) == 2:
            raise ValueError("shape must be [B, C, H, W] or [C, H, W]")
        if len(shape) == 3:
            b, c, h, w = 1, int(shape[0]), int(shape[1]), int(shape[2])
        elif len(shape) == 4:
            b, c, h, w = map(int, shape)
        else:
            raise ValueError("shape must be [C, H, W] or [B, C, H, W]")

        if len(streams) != 3:
            raise ValueError("non-uniform latent streams must contain 3 byte streams")

        mask_raw = _decompress_stream(streams[0], config)
        mask_bits = np.unpackbits(
            np.frombuffer(mask_raw, dtype=np.uint8),
            bitorder="little",
            count=b * h * w,
        ).astype(np.bool_)
        mask_spatial = mask_bits.reshape(b, 1, h, w)
        mask_bc = np.broadcast_to(mask_spatial, (b, c, h, w)).reshape(-1)

        hot_values = np.frombuffer(
            _decompress_stream(streams[1], config), dtype=np.int8
        )
        cold_count = int((~mask_bc).sum())
        cold_values = _unpack_signed(
            _decompress_stream(streams[2], config), cold_count, config.cold_bits
        )

        flat = np.zeros(b * c * h * w, dtype=np.float32)
        flat[mask_bc] = (
            hot_values[: int(mask_bc.sum())].astype(np.float32)
            * config.hot_quant_step
        )
        flat[~mask_bc] = (
            cold_values[:cold_count].astype(np.float32)
            * config.cold_quant_step
        )
        arr = flat.reshape(b, c, h, w).astype(np.float32)
        return torch.from_numpy(arr).to(device=device)

    @staticmethod
    def decode_uniform_int8(
        streams: Sequence[bytes],
        shape: Sequence[int],
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Compatibility decoder for a single zlib-compressed INT8 stream."""
        if len(shape) == 3:
            b, c, h, w = 1, int(shape[0]), int(shape[1]), int(shape[2])
        elif len(shape) == 4:
            b, c, h, w = map(int, shape)
        else:
            raise ValueError("shape must be [C, H, W] or [B, C, H, W]")
        raw = zlib.decompress(streams[0])
        arr = np.frombuffer(raw, dtype=np.int8).copy().reshape(b, c, h, w)
        return torch.from_numpy(arr).float().to(device=device)
