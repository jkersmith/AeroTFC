"""SDRF-Net deployment backend: AV1 base + saliency-guided ROI.

This is the production deployment configuration of SDRF-Net. It combines an
AV1 intra-frame base layer (via libaom-av1) with task-aware JPEG ROI
enhancement blocks selected by SDRF-Net's lightweight saliency student
(36K parameters, distilled from an offline YOLO teacher).

The rate controller predicts an AVIF operating point from a low-resolution
proxy. The default single-pass mode accepts content-dependent size variation;
an optional strict mode retains byte-count feedback and bounded retries.

The full SDRF-Net neural codec path (dual-branch encoder + scale hyperprior,
no bottleneck by default) is available via --backend neural for ablations
and continued training.
"""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import Future, ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any, TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from ..channel_coding import HEADER_STRUCT as CHANNEL_HEADER_STRUCT
from ..channel_coding import unwrap_payload, wrap_payload
from .rate_control import (
    channel_scheme as resolve_channel_scheme,
    rate_control_mode as resolve_rate_control_mode,
)

if TYPE_CHECKING:
    from ..models import CompressionModel
    from ..models.saliency_net import SaliencyNet


FAST_MAGIC = b"SDRFFST1"
FAST_VERSION = 1
FAST_PREFIX = struct.Struct("<8sBI")


@dataclass(frozen=True)
class FastCodecConfig:
    target_ratio: float = 2.5
    rate_control_mode: str = "strict"
    cpu_used: int = 5
    codec_threads: int = 2
    pixel_format: str = "yuv420p10le"
    encoder: str = "libaom-av1"
    crf_offset: int = 0
    nvenc_preset: str = "p7"
    nvenc_tune: str = "hq"
    rate_a: float = 10.5
    rate_b: float = 12.0
    rate_gradient: float = 0.0
    rate_laplacian: float = 0.0
    rate_entropy: float = 0.0
    rate_proxy_bpp: float = 0.0
    proxy_enabled: bool = False
    proxy_max_size: int = 1024
    proxy_crf: int = 33
    reference_ratio: float = 2.5
    size_slope: float = 0.06
    min_crf: int = 0
    max_crf: int = 63
    max_rate_passes: int = 2
    max_safety_passes: int = 4
    max_neighbor_passes: int = 4
    underfill_retry_ratio: float = 1.08
    header_reserve: int = 4096
    roi_enabled: bool = True
    roi_mode: str = "task_replacement"
    roi_block_size: int = 128
    roi_candidate_blocks: int = 192
    roi_jpeg_quality: int = 20
    roi_residual_gain: float = 8.0
    roi_feather: int = 4
    roi_edge_weight: float = 0.25
    roi_saliency_weight: float = 0.10
    roi_task_quantile: float = 0.80
    roi_task_min_score: float = 0.20
    roi_task_score_power: float = 2.0
    roi_task_context_blocks: int = 1
    roi_base_reserve_fraction: float = 0.06
    saliency_max_size: int = 1024
    roi_parallel: bool = True

    @classmethod
    def from_dict(
        cls,
        config: dict[str, Any],
        target_ratio: float | None = None,
        disable_rate_control: bool = False,
    ) -> "FastCodecConfig":
        fast = config.get("fast_codec", {})
        rate = fast.get("rate_predictor", {})
        roi = fast.get("roi_refinement", {})
        configured_ratio = fast.get(
            "target_ratio_vs_input",
            config.get("rate_control", {}).get("target_ratio_vs_input", 2.5),
        )
        mode = (
            "single_pass"
            if disable_rate_control
            else str(rate.get("mode", resolve_rate_control_mode(config))).lower()
        )
        return cls(
            target_ratio=float(target_ratio or configured_ratio),
            rate_control_mode=mode,
            cpu_used=int(fast.get("cpu_used", 5)),
            codec_threads=int(fast.get("codec_threads", 2)),
            pixel_format=str(fast.get("pixel_format", "yuv420p10le")),
            encoder=str(fast.get("encoder", "libaom-av1")),
            crf_offset=int(rate.get("crf_offset", 0)),
            nvenc_preset=str(fast.get("nvenc_preset", "p7")),
            nvenc_tune=str(fast.get("nvenc_tune", "hq")),
            rate_a=float(rate.get("source_bpp_slope", 10.5)),
            rate_b=float(rate.get("intercept", 12.0)),
            rate_gradient=float(rate.get("gradient_slope", 0.0)),
            rate_laplacian=float(rate.get("laplacian_slope", 0.0)),
            rate_entropy=float(rate.get("entropy_slope", 0.0)),
            rate_proxy_bpp=float(rate.get("proxy_bpp_slope", 0.0)),
            proxy_enabled=bool(rate.get("proxy_enabled", False)),
            proxy_max_size=int(rate.get("proxy_max_size", 1024)),
            proxy_crf=int(rate.get("proxy_crf", 33)),
            reference_ratio=float(rate.get("reference_ratio", 2.5)),
            size_slope=float(rate.get("size_slope", 0.06)),
            min_crf=int(rate.get("min_crf", 0)),
            max_crf=int(rate.get("max_crf", 63)),
            max_rate_passes=int(rate.get("max_passes", 2)),
            max_safety_passes=int(rate.get("max_safety_passes", 4)),
            max_neighbor_passes=int(
                rate.get("max_neighbor_passes", rate.get("max_safety_passes", 4))
            ),
            underfill_retry_ratio=float(rate.get("underfill_retry_ratio", 1.08)),
            header_reserve=int(fast.get("header_reserve", 4096)),
            roi_enabled=bool(roi.get("enabled", True)),
            roi_mode=str(roi.get("mode", "task_replacement")),
            roi_block_size=int(roi.get("block_size", 128)),
            roi_candidate_blocks=int(roi.get("candidate_blocks", 192)),
            roi_jpeg_quality=int(roi.get("jpeg_quality", 20)),
            roi_residual_gain=float(roi.get("residual_gain", 8.0)),
            roi_feather=int(roi.get("feather", 4)),
            roi_edge_weight=float(roi.get("edge_weight", 0.25)),
            roi_saliency_weight=float(roi.get("saliency_weight", 0.10)),
            roi_task_quantile=float(roi.get("task_quantile", 0.80)),
            roi_task_min_score=float(roi.get("task_min_score", 0.20)),
            roi_task_score_power=float(roi.get("task_score_power", 2.0)),
            roi_task_context_blocks=int(roi.get("task_context_blocks", 1)),
            roi_base_reserve_fraction=float(
                roi.get("base_reserve_fraction", 0.06)
            ),
            saliency_max_size=int(roi.get("saliency_max_size", 1024)),
            roi_parallel=bool(roi.get("parallel", True)),
        )

    def validate(self) -> None:
        if self.target_ratio <= 0:
            raise ValueError("target_ratio must be positive")
        if self.rate_control_mode not in {"single_pass", "strict"}:
            raise ValueError(
                "fast rate-control mode must be 'single_pass' or 'strict'"
            )
        if not 0 <= self.cpu_used <= 8:
            raise ValueError("fast_codec.cpu_used must be in [0, 8]")
        if self.codec_threads < 1:
            raise ValueError("fast_codec.codec_threads must be positive")
        if self.encoder not in {"libaom-av1", "av1_nvenc"}:
            raise ValueError("fast_codec.encoder must be libaom-av1 or av1_nvenc")
        if self.size_slope <= 0:
            raise ValueError("fast_codec.rate_predictor.size_slope must be positive")
        if self.min_crf > self.max_crf:
            raise ValueError("fast_codec min_crf must not exceed max_crf")
        if (
            self.max_rate_passes < 1
            or self.max_safety_passes < 0
            or self.max_neighbor_passes < 0
        ):
            raise ValueError("fast codec rate-pass counts must be non-negative")
        if self.roi_block_size <= 0:
            raise ValueError("fast_codec.roi_refinement.block_size must be positive")
        if self.roi_mode not in {"task_replacement", "residual"}:
            raise ValueError(
                "fast_codec.roi_refinement.mode must be task_replacement or residual"
            )
        if self.roi_residual_gain <= 0:
            raise ValueError("fast_codec.roi_refinement.residual_gain must be positive")
        if not 0.0 <= self.roi_task_quantile < 1.0:
            raise ValueError(
                "fast_codec.roi_refinement.task_quantile must be in [0, 1)"
            )
        if not 0.0 <= self.roi_task_min_score <= 1.0:
            raise ValueError(
                "fast_codec.roi_refinement.task_min_score must be in [0, 1]"
            )
        if self.roi_task_score_power <= 0.0:
            raise ValueError(
                "fast_codec.roi_refinement.task_score_power must be positive"
            )
        if self.roi_task_context_blocks < 0:
            raise ValueError(
                "fast_codec.roi_refinement.task_context_blocks must be non-negative"
            )
        if not 0.0 <= self.roi_base_reserve_fraction < 0.5:
            raise ValueError(
                "fast_codec.roi_refinement.base_reserve_fraction must be in [0, 0.5)"
            )


@dataclass
class _PatchCandidate:
    metadata: dict[str, Any]
    payload: bytes
    decoded: np.ndarray
    gain_per_byte: float


def _require_ffmpeg() -> str:
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError(
            "fast codec requires ffmpeg with the libaom-av1 encoder and AVIF muxer"
        )
    return executable


def _run_ffmpeg(args: list[str]) -> float:
    executable = _require_ffmpeg()
    started = time.perf_counter()
    completed = subprocess.run(
        [executable, "-y", "-hide_banner", "-loglevel", "error", *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed: {message}")
    return time.perf_counter() - started


def _encode_avif(source: str, output: str, crf: int, cfg: FastCodecConfig) -> float:
    if cfg.encoder == "av1_nvenc":
        return _run_ffmpeg([
            "-i", source,
            "-frames:v", "1",
            "-c:v", "av1_nvenc",
            "-preset", cfg.nvenc_preset,
            "-tune", cfg.nvenc_tune,
            "-rc", "vbr",
            "-cq", str(crf),
            "-b:v", "0",
            "-pix_fmt", "p010le",
            "-f", "avif",
            output,
        ])
    return _run_ffmpeg([
        "-i", source,
        "-frames:v", "1",
        "-c:v", "libaom-av1",
        "-still-picture", "1",
        "-crf", str(crf),
        "-b:v", "0",
        "-threads", str(cfg.codec_threads),
        "-cpu-used", str(cfg.cpu_used),
        "-pix_fmt", cfg.pixel_format,
        "-f", "avif",
        output,
    ])


def _decode_avif(source: str, output: str, threads: int = 2) -> float:
    return _run_ffmpeg([
        "-threads", str(threads), "-i", source, "-frames:v", "1", output
    ])


def _pack_fast_payload(
    base_stream: bytes,
    image_size: tuple[int, int],
    crf: int,
    cfg: FastCodecConfig,
    patches: list[tuple[dict[str, Any], bytes]],
) -> bytes:
    patch_meta = []
    patch_data = bytearray()
    for metadata, payload in patches:
        item = dict(metadata)
        item["length"] = len(payload)
        patch_meta.append(item)
        patch_data.extend(payload)
    header = {
        "version": FAST_VERSION,
        "codec": "fast-avif-roi",
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "base_length": len(base_stream),
        "base_crf": int(crf),
        "pixel_format": cfg.pixel_format,
        "patches": patch_meta,
    }
    header_bytes = json.dumps(
        header, ensure_ascii=True, separators=(",", ":")
    ).encode("ascii")
    return (
        FAST_PREFIX.pack(FAST_MAGIC, FAST_VERSION, len(header_bytes))
        + header_bytes
        + base_stream
        + bytes(patch_data)
    )


def _fast_container_size(
    base_stream: bytes,
    image_size: tuple[int, int],
    crf: int,
    cfg: FastCodecConfig,
    patches: list[tuple[dict[str, Any], bytes]],
    scheme: str,
) -> int:
    patch_meta = []
    patch_bytes = 0
    for metadata, payload in patches:
        item = dict(metadata)
        item["length"] = len(payload)
        patch_meta.append(item)
        patch_bytes += len(payload)
    header = {
        "version": FAST_VERSION,
        "codec": "fast-avif-roi",
        "width": int(image_size[0]),
        "height": int(image_size[1]),
        "base_length": len(base_stream),
        "base_crf": int(crf),
        "pixel_format": cfg.pixel_format,
        "patches": patch_meta,
    }
    header_length = len(
        json.dumps(header, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    )
    raw_length = FAST_PREFIX.size + header_length + len(base_stream) + patch_bytes
    channel_header_length = CHANNEL_HEADER_STRUCT.size
    if scheme == "none":
        return channel_header_length + raw_length
    if scheme == "hamming12_8":
        return channel_header_length + (raw_length * 12 + 7) // 8
    raise ValueError(f"unsupported channel scheme: {scheme}")


def _unpack_fast_payload(
    payload: bytes,
) -> tuple[dict[str, Any], bytes, list[tuple[dict[str, Any], bytes]]]:
    if len(payload) < FAST_PREFIX.size:
        raise ValueError("fast payload is too small")
    magic, version, header_length = FAST_PREFIX.unpack(payload[:FAST_PREFIX.size])
    if magic != FAST_MAGIC or version != FAST_VERSION:
        raise ValueError("not a supported fast codec payload")
    header_start = FAST_PREFIX.size
    header_end = header_start + int(header_length)
    if header_end > len(payload):
        raise ValueError("truncated fast codec header")
    header = json.loads(payload[header_start:header_end].decode("ascii"))
    base_start = header_end
    base_end = base_start + int(header["base_length"])
    if base_end > len(payload):
        raise ValueError("truncated AVIF base stream")
    base_stream = payload[base_start:base_end]
    offset = base_end
    patches = []
    for metadata in header.get("patches", []):
        length = int(metadata["length"])
        end = offset + length
        if end > len(payload):
            raise ValueError("truncated ROI refinement stream")
        patches.append((metadata, payload[offset:end]))
        offset = end
    if offset != len(payload):
        raise ValueError("unexpected trailing bytes in fast codec payload")
    return header, base_stream, patches


def is_fast_container(path: str) -> bool:
    try:
        with open(path, "rb") as stream:
            raw_payload, _ = unwrap_payload(stream.read())
        return raw_payload.startswith(FAST_MAGIC)
    except (OSError, ValueError):
        return False


def _predict_crf(
    source_bytes: int,
    pixel_count: int,
    cfg: FastCodecConfig,
    complexity: dict[str, float] | None = None,
    target_ratio: float | None = None,
) -> int:
    source_bpp = source_bytes * 8.0 / max(pixel_count, 1)
    complexity = complexity or {}
    effective_ratio = target_ratio or cfg.target_ratio
    ratio_adjustment = math.log(effective_ratio / cfg.reference_ratio) / cfg.size_slope
    predicted = math.ceil(
        cfg.rate_a * source_bpp
        + cfg.rate_gradient * complexity.get("gradient", 0.0)
        + cfg.rate_laplacian * complexity.get("laplacian", 0.0)
        + cfg.rate_entropy * complexity.get("entropy", 0.0)
        + cfg.rate_proxy_bpp * complexity.get("proxy_bpp", 0.0)
        + cfg.rate_b
        + cfg.crf_offset
        + ratio_adjustment
    )
    return max(cfg.min_crf, min(cfg.max_crf, predicted))


def image_complexity_features(
    image: Image.Image,
    max_size: int = 512,
) -> dict[str, float]:
    """Compute inexpensive resolution-normalized texture features."""
    width, height = image.size
    scale = min(1.0, max_size / max(width, height))
    resized = image.resize(
        (max(16, int(round(width * scale))), max(16, int(round(height * scale)))),
        Image.Resampling.BILINEAR,
    ).convert("L")
    gray = np.asarray(resized, dtype=np.float32) / 255.0
    grad_x = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
    grad_y = np.abs(gray[1:, :] - gray[:-1, :]).mean()
    center = gray[1:-1, 1:-1]
    laplacian = (
        4.0 * center
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    histogram = np.bincount(
        np.asarray(resized, dtype=np.uint8).reshape(-1), minlength=256
    ).astype(np.float64)
    probabilities = histogram / max(float(histogram.sum()), 1.0)
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log2(probabilities)) / 8.0)
    return {
        "gradient": float(grad_x + grad_y),
        "laplacian": float(np.mean(np.abs(laplacian))),
        "entropy": entropy,
    }


def proxy_rate_feature(
    image: Image.Image,
    cfg: FastCodecConfig,
    temporary: Path,
    tag: str = "proxy",
) -> tuple[float, float]:
    """Measure a low-resolution AVIF bpp proxy for full-image rate prediction."""
    started = time.perf_counter()
    width, height = image.size
    scale = min(1.0, cfg.proxy_max_size / max(width, height))
    proxy = image.resize(
        (max(16, int(round(width * scale))), max(16, int(round(height * scale)))),
        Image.Resampling.BILINEAR,
    ).convert("RGB")
    source = temporary / f"{tag}_proxy.png"
    output = temporary / f"{tag}_proxy.avif"
    proxy.save(source, format="PNG", compress_level=1)
    _encode_avif(str(source), str(output), cfg.proxy_crf, cfg)
    bpp = output.stat().st_size * 8.0 / (proxy.width * proxy.height)
    return bpp, time.perf_counter() - started


def _feather_mask(height: int, width: int, feather: int) -> np.ndarray:
    if feather <= 0:
        return np.ones((height, width, 1), dtype=np.float32)
    fy = min(feather, max(1, height // 2))
    fx = min(feather, max(1, width // 2))
    y = np.ones(height, dtype=np.float32)
    x = np.ones(width, dtype=np.float32)
    y[:fy] = np.linspace(0.0, 1.0, fy, endpoint=False)
    y[-fy:] = np.linspace(1.0, 0.0, fy, endpoint=False)
    x[:fx] = np.linspace(0.0, 1.0, fx, endpoint=False)
    x[-fx:] = np.linspace(1.0, 0.0, fx, endpoint=False)
    return (y[:, None] * x[None, :])[..., None]


@torch.no_grad()
def _model_saliency(
    image: Image.Image,
    model: "CompressionModel | SaliencyNet | None",
    max_size: int,
) -> np.ndarray | None:
    if model is None:
        return None
    width, height = image.size
    scale = min(1.0, max_size / max(width, height))
    resized = image.resize(
        (max(16, int(round(width * scale))), max(16, int(round(height * scale)))),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    device = next(model.parameters()).device
    tensor = tensor.to(device)
    saliency_model = model.get_saliency_net() if hasattr(model, "get_saliency_net") else model
    saliency = saliency_model(tensor)
    return saliency[0, 0].detach().float().cpu().numpy()


def _block_saliency(
    saliency: np.ndarray | None,
    y0: int,
    x0: int,
    height: int,
    width: int,
    image_height: int,
    image_width: int,
) -> float:
    if saliency is None:
        return 0.0
    sal_h, sal_w = saliency.shape
    sy0 = max(0, min(sal_h - 1, int(y0 * sal_h / image_height)))
    sx0 = max(0, min(sal_w - 1, int(x0 * sal_w / image_width)))
    sy1 = max(sy0 + 1, min(sal_h, math.ceil((y0 + height) * sal_h / image_height)))
    sx1 = max(sx0 + 1, min(sal_w, math.ceil((x0 + width) * sal_w / image_width)))
    return float(np.mean(saliency[sy0:sy1, sx0:sx1]))


def _patch_edge_score(patch: np.ndarray) -> float:
    rgb = patch.astype(np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.abs(gray[:, 2:] - gray[:, :-2]).mean() if gray.shape[1] > 2 else 0.0
    gy = np.abs(gray[2:, :] - gray[:-2, :]).mean() if gray.shape[0] > 2 else 0.0
    return float(gx + gy) / 255.0


def _encode_residual_patch(
    original: np.ndarray,
    base: np.ndarray,
    cfg: FastCodecConfig,
) -> tuple[bytes, np.ndarray]:
    mapped = np.clip(
        (original.astype(np.float32) - base.astype(np.float32))
        * cfg.roi_residual_gain
        + 128.0,
        0.0,
        255.0,
    ).round().astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(mapped, mode="RGB").save(
        stream,
        format="JPEG",
        quality=max(1, min(95, cfg.roi_jpeg_quality)),
        subsampling=2,
        optimize=False,
    )
    payload = stream.getvalue()
    decoded_residual = np.asarray(
        Image.open(io.BytesIO(payload)).convert("RGB"), dtype=np.float32
    )
    decoded = np.clip(
        base.astype(np.float32)
        + (decoded_residual - 128.0) / cfg.roi_residual_gain,
        0.0,
        255.0,
    )
    return payload, decoded


def _build_roi_candidates(
    original: np.ndarray,
    base: np.ndarray,
    cfg: FastCodecConfig,
    saliency: np.ndarray | None,
) -> list[_PatchCandidate]:
    image_height, image_width = original.shape[:2]
    block = cfg.roi_block_size
    ranked: list[tuple[float, int, int, int, int]] = []
    for y0 in range(0, image_height, block):
        for x0 in range(0, image_width, block):
            height = min(block, image_height - y0)
            width = min(block, image_width - x0)
            original_patch = original[y0:y0 + height, x0:x0 + width]
            base_patch = base[y0:y0 + height, x0:x0 + width]
            diff = original_patch.astype(np.int16) - base_patch.astype(np.int16)
            mse = float(np.mean(diff.astype(np.float32) ** 2))
            edge = _patch_edge_score(original_patch)
            task = _block_saliency(
                saliency, y0, x0, height, width, image_height, image_width
            )
            score = mse * (
                1.0 + cfg.roi_edge_weight * edge + cfg.roi_saliency_weight * task
            )
            ranked.append((score, y0, x0, height, width))
    ranked.sort(reverse=True)

    candidates: list[_PatchCandidate] = []
    for _, y0, x0, height, width in ranked[:cfg.roi_candidate_blocks]:
        original_patch = original[y0:y0 + height, x0:x0 + width]
        base_patch = base[y0:y0 + height, x0:x0 + width]
        payload, decoded = _encode_residual_patch(original_patch, base_patch, cfg)
        mask = _feather_mask(height, width, cfg.roi_feather)
        blended = base_patch.astype(np.float32) * (1.0 - mask) + decoded * mask
        old_error = original_patch.astype(np.float32) - base_patch.astype(np.float32)
        new_error = original_patch.astype(np.float32) - blended
        gain = float(np.sum(old_error * old_error) - np.sum(new_error * new_error))
        if gain <= 0:
            continue
        metadata = {
            "x": x0,
            "y": y0,
            "width": width,
            "height": height,
            "codec": "jpeg-residual",
            "gain": cfg.roi_residual_gain,
            "feather": cfg.roi_feather,
        }
        candidates.append(_PatchCandidate(
            metadata=metadata,
            payload=payload,
            decoded=decoded,
            gain_per_byte=gain / max(len(payload), 1),
        ))
    candidates.sort(key=lambda item: item.gain_per_byte, reverse=True)
    return candidates


def _build_task_replacement_candidates(
    image: Image.Image,
    cfg: FastCodecConfig,
    model: "CompressionModel | SaliencyNet | None",
) -> tuple[list[_PatchCandidate], float]:
    started = time.perf_counter()
    original = np.asarray(image, dtype=np.uint8)
    saliency = _model_saliency(image, model, cfg.saliency_max_size)
    if saliency is None:
        return [], time.perf_counter() - started

    image_height, image_width = original.shape[:2]
    block = cfg.roi_block_size
    if cfg.roi_task_context_blocks > 0:
        radius = max(
            1,
            math.ceil(block * saliency.shape[0] / max(image_height, 1)),
        ) * cfg.roi_task_context_blocks
        saliency_tensor = torch.from_numpy(saliency).unsqueeze(0).unsqueeze(0)
        saliency = F.max_pool2d(
            saliency_tensor,
            kernel_size=2 * radius + 1,
            stride=1,
            padding=radius,
        )[0, 0].numpy()

    blocks: list[tuple[float, float, float, int, int, int, int]] = []
    for y0 in range(0, image_height, block):
        for x0 in range(0, image_width, block):
            height = min(block, image_height - y0)
            width = min(block, image_width - x0)
            patch = original[y0:y0 + height, x0:x0 + width]
            edge = _patch_edge_score(patch)
            contrast = float(np.std(patch.astype(np.float32))) / 255.0
            task = _block_saliency(
                saliency, y0, x0, height, width, image_height, image_width
            )
            blocks.append((task, edge, contrast, y0, x0, height, width))

    task_values = np.asarray([item[0] for item in blocks], dtype=np.float32)
    task_cutoff = float(np.quantile(task_values, cfg.roi_task_quantile))
    task_peak = float(np.max(task_values))
    task_scale = task_peak - task_cutoff
    if task_scale <= 1e-6:
        return [], time.perf_counter() - started

    ranked: list[tuple[float, float, int, int, int, int]] = []
    for task, edge, contrast, y0, x0, height, width in blocks:
        task_priority = float(np.clip(
            (task - task_cutoff) / task_scale, 0.0, 1.0
        ))
        if task_priority < cfg.roi_task_min_score:
            continue
        texture_tiebreak = 1.0 + cfg.roi_edge_weight * edge + 0.05 * contrast
        score = task_priority ** cfg.roi_task_score_power * texture_tiebreak
        ranked.append((score, task_priority, y0, x0, height, width))
    ranked.sort(reverse=True)

    candidates: list[_PatchCandidate] = []
    for score, task_priority, y0, x0, height, width in ranked[
        :cfg.roi_candidate_blocks
    ]:
        patch = original[y0:y0 + height, x0:x0 + width]
        stream = io.BytesIO()
        Image.fromarray(patch, mode="RGB").save(
            stream,
            format="JPEG",
            quality=max(1, min(95, cfg.roi_jpeg_quality)),
            subsampling=2,
            optimize=False,
        )
        payload = stream.getvalue()
        metadata = {
            "x": x0,
            "y": y0,
            "width": width,
            "height": height,
            "codec": "jpeg-replacement",
            "feather": cfg.roi_feather,
            "task_score": task_priority,
        }
        candidates.append(_PatchCandidate(
            metadata=metadata,
            payload=payload,
            decoded=np.empty((0,), dtype=np.uint8),
            gain_per_byte=score / max(len(payload), 1),
        ))
    candidates.sort(key=lambda item: item.gain_per_byte, reverse=True)
    return candidates, time.perf_counter() - started


def _quality_gate_task_replacements(
    candidates: list[_PatchCandidate],
    original: np.ndarray,
    base: np.ndarray,
    cfg: FastCodecConfig,
) -> list[_PatchCandidate]:
    if not candidates:
        return []
    accepted: list[_PatchCandidate] = []
    for candidate in candidates:
        metadata = candidate.metadata
        x0 = int(metadata["x"])
        y0 = int(metadata["y"])
        width = int(metadata["width"])
        height = int(metadata["height"])
        original_patch = original[y0:y0 + height, x0:x0 + width].astype(np.float32)
        base_patch = base[y0:y0 + height, x0:x0 + width].astype(np.float32)
        decoded = np.asarray(
            Image.open(io.BytesIO(candidate.payload)).convert("RGB"),
            dtype=np.float32,
        )
        mask = _feather_mask(height, width, cfg.roi_feather)
        blended = base_patch * (1.0 - mask) + decoded * mask
        old_error = original_patch - base_patch
        new_error = original_patch - blended
        gain = float(np.sum(old_error * old_error) - np.sum(new_error * new_error))
        if gain <= 0.0:
            continue
        task_score = float(metadata.get("task_score", 0.0))
        if task_score < cfg.roi_task_min_score:
            continue
        task_weight = task_score ** cfg.roi_task_score_power
        accepted.append(_PatchCandidate(
            metadata=metadata,
            payload=candidate.payload,
            decoded=np.empty((0,), dtype=np.uint8),
            gain_per_byte=(gain / max(len(candidate.payload), 1)) * task_weight,
        ))
    accepted.sort(key=lambda item: item.gain_per_byte, reverse=True)
    return accepted


def _apply_decoded_patch(
    reconstruction: np.ndarray,
    metadata: dict[str, Any],
    payload: bytes,
) -> None:
    x0 = int(metadata["x"])
    y0 = int(metadata["y"])
    width = int(metadata["width"])
    height = int(metadata["height"])
    feather = int(metadata.get("feather", 0))
    base = reconstruction[y0:y0 + height, x0:x0 + width].astype(np.float32)
    decoded_stream = np.asarray(
        Image.open(io.BytesIO(payload)).convert("RGB"), dtype=np.float32
    )
    if metadata.get("codec") == "jpeg-replacement":
        decoded = decoded_stream
    else:
        gain = float(metadata["gain"])
        decoded = np.clip(base + (decoded_stream - 128.0) / gain, 0.0, 255.0)
    mask = _feather_mask(height, width, feather)
    reconstruction[y0:y0 + height, x0:x0 + width] = np.round(
        base * (1.0 - mask) + decoded * mask
    ).astype(np.uint8)


def _save_roi_heatmap(
    image: Image.Image,
    patches: list[tuple[dict[str, Any], bytes]],
    output_path: str,
) -> None:
    overlay = image.convert("RGBA")
    tint = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(tint)
    for metadata, _ in patches:
        x0 = int(metadata["x"])
        y0 = int(metadata["y"])
        x1 = x0 + int(metadata["width"])
        y1 = y0 + int(metadata["height"])
        draw.rectangle((x0, y0, x1, y1), fill=(225, 52, 52, 70), outline=(225, 52, 52, 180), width=2)
    result = Image.alpha_composite(overlay, tint).convert("RGB")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    result.save(output_path)


def compress_fast(
    input_path: str,
    output_path: str,
    config: dict[str, Any],
    model: "CompressionModel | SaliencyNet | None" = None,
    channel_scheme: str | None = None,
    heatmap_output: str | None = None,
    target_ratio: float | None = None,
    disable_rate_control: bool = False,
) -> str:
    """Compress one image with predictive rate control and optional ROI refinement."""
    cfg = FastCodecConfig.from_dict(
        config,
        target_ratio=target_ratio,
        disable_rate_control=disable_rate_control,
    )
    cfg.validate()
    scheme = resolve_channel_scheme(config, channel_scheme)
    image = Image.open(input_path).convert("RGB")
    width, height = image.size
    source_bytes = os.path.getsize(input_path)
    target_bytes = int(source_bytes / cfg.target_ratio)
    reserve_task_bytes = (
        cfg.roi_enabled
        and cfg.roi_mode == "task_replacement"
        and model is not None
    )
    rate_target_bytes = max(
        1,
        math.floor(
            target_bytes * (
                1.0 - cfg.roi_base_reserve_fraction
                if reserve_task_bytes else 1.0
            )
        ),
    )
    total_started = time.perf_counter()
    complexity = image_complexity_features(image)
    encode_time = 0.0
    proxy_time = 0.0
    attempts: list[tuple[int, bytes, bytes, int]] = []
    replacement_executor: ThreadPoolExecutor | None = None
    replacement_future: Future[tuple[list[_PatchCandidate], float]] | None = None
    replacement_result: tuple[list[_PatchCandidate], float] | None = None
    if cfg.roi_enabled and cfg.roi_mode == "task_replacement":
        if cfg.roi_parallel:
            replacement_executor = ThreadPoolExecutor(max_workers=1)
            replacement_future = replacement_executor.submit(
                _build_task_replacement_candidates, image.copy(), cfg, model
            )
        else:
            replacement_result = _build_task_replacement_candidates(
                image.copy(), cfg, model
            )
    with tempfile.TemporaryDirectory(prefix="compress-connect-fast-") as tmp_name:
        tmp = Path(tmp_name)
        if cfg.proxy_enabled:
            complexity["proxy_bpp"], proxy_time = proxy_rate_feature(
                image, cfg, tmp, tag="input"
            )
        # Predict against the base-layer allocation, not the final container
        # target, so a single pass still leaves room for task ROI payloads.
        base_target_ratio = source_bytes / max(rate_target_bytes, 1)
        predicted_crf = _predict_crf(
            source_bytes,
            width * height,
            cfg,
            complexity=complexity,
            target_ratio=base_target_ratio,
        )
        print(
            f"Fast codec: {width}x{height}, target={cfg.target_ratio:.2f}x "
            f"({target_bytes:,} B), predicted_crf={predicted_crf}, "
            f"mode={cfg.rate_control_mode}, cpu_used={cfg.cpu_used}, "
            f"proxy_bpp={complexity.get('proxy_bpp', 0.0):.4f}"
        )
        crf = predicted_crf
        visited: set[int] = set()
        strict_rate_control = cfg.rate_control_mode == "strict"
        pass_limit = max(1, cfg.max_rate_passes) if strict_rate_control else 1
        pass_index = 0
        while pass_index < pass_limit:
            crf = max(cfg.min_crf, min(cfg.max_crf, crf))
            if crf in visited:
                break
            visited.add(crf)
            avif_path = tmp / f"base_q{crf}.avif"
            encode_time += _encode_avif(input_path, str(avif_path), crf, cfg)
            base_stream = avif_path.read_bytes()
            raw = _pack_fast_payload(base_stream, (width, height), crf, cfg, [])
            container, _ = wrap_payload(raw, scheme=scheme)  # type: ignore[arg-type]
            attempts.append((crf, base_stream, container, len(container)))
            print(
                f"  rate pass {pass_index + 1}: crf={crf}, "
                f"base={len(base_stream):,} B, container={len(container):,} B"
            )
            pass_index += 1

            size_ratio = len(container) / max(rate_target_bytes, 1)
            valid_so_far = [item for item in attempts if item[3] <= rate_target_bytes]
            oversized_so_far = [item for item in attempts if item[3] > rate_target_bytes]
            if valid_so_far and oversized_so_far:
                best_valid = max(valid_so_far, key=lambda item: item[3])
                underfill = rate_target_bytes / max(best_valid[3], 1)
                oversized_q = max(item[0] for item in oversized_so_far)
                valid_q = min(item[0] for item in valid_so_far)
                can_refine = (
                    strict_rate_control
                    and
                    underfill > cfg.underfill_retry_ratio
                    and valid_q - oversized_q > 1
                    and pass_limit < cfg.max_rate_passes + cfg.max_safety_passes
                )
                if can_refine:
                    crf = (oversized_q + valid_q) // 2
                    if pass_index >= pass_limit:
                        pass_limit += 1
                        print(
                            "  Rate bracket pass enabled to use the remaining byte budget"
                        )
                    continue
                # Adjacent integer CRFs leave no closer base-layer operating
                # point. The ROI layer consumes the remaining budget.
                break
            if size_ratio > 1.0:
                delta = max(1, math.ceil(math.log(size_ratio) / cfg.size_slope))
                crf += delta
                if (
                    strict_rate_control
                    and
                    pass_index >= pass_limit
                    and not any(item[3] <= rate_target_bytes for item in attempts)
                    and pass_limit < cfg.max_rate_passes + cfg.max_safety_passes
                    and crf <= cfg.max_crf
                ):
                    pass_limit += 1
                    print("  Rate safety pass enabled to satisfy the byte budget")
                continue
            underfill = rate_target_bytes / max(len(container), 1)
            if underfill > cfg.underfill_retry_ratio:
                delta = max(1, math.floor(math.log(underfill) / cfg.size_slope))
                crf -= delta
                continue
            break

        # The predictor may stop after finding a valid base stream while the
        # next higher-quality integer CRF still fits. Verify neighboring CRFs
        # before allocating any residual budget to ROI refinement.
        valid = [attempt for attempt in attempts if attempt[3] <= rate_target_bytes]
        if strict_rate_control and valid:
            best_valid = max(valid, key=lambda item: item[3])
            probe_crf = best_valid[0] - 1
            neighbor_passes = 0
            while probe_crf >= cfg.min_crf and neighbor_passes < cfg.max_neighbor_passes:
                existing = next(
                    (attempt for attempt in attempts if attempt[0] == probe_crf),
                    None,
                )
                if existing is None:
                    avif_path = tmp / f"base_q{probe_crf}.avif"
                    encode_time += _encode_avif(
                        input_path, str(avif_path), probe_crf, cfg
                    )
                    probe_stream = avif_path.read_bytes()
                    probe_raw = _pack_fast_payload(
                        probe_stream, (width, height), probe_crf, cfg, []
                    )
                    probe_container, _ = wrap_payload(
                        probe_raw, scheme=scheme
                    )  # type: ignore[arg-type]
                    existing = (
                        probe_crf,
                        probe_stream,
                        probe_container,
                        len(probe_container),
                    )
                    attempts.append(existing)
                    print(
                        f"  neighbor pass {neighbor_passes + 1}: crf={probe_crf}, "
                        f"base={len(probe_stream):,} B, "
                        f"container={len(probe_container):,} B"
                    )
                neighbor_passes += 1
                if existing[3] > rate_target_bytes:
                    break
                best_valid = existing
                probe_crf -= 1
            valid = [attempt for attempt in attempts if attempt[3] <= rate_target_bytes]
        if valid:
            selected_crf, base_stream, base_container, _ = max(
                valid, key=lambda item: item[3]
            )
        else:
            selected_crf, base_stream, base_container, _ = min(
                attempts, key=lambda item: item[3]
            )

        selected_patches: list[tuple[dict[str, Any], bytes]] = []
        analysis_time = 0.0
        refinement_time = 0.0
        base_budget_left = target_bytes - len(base_container)
        if (
            cfg.roi_enabled
            and cfg.roi_mode == "task_replacement"
            and base_budget_left > cfg.header_reserve
            and (replacement_future is not None or replacement_result is not None)
        ):
            if replacement_result is not None:
                candidates, analysis_time = replacement_result
            else:
                assert replacement_future is not None
                candidates, analysis_time = replacement_future.result()
            quality_gate_started = time.perf_counter()
            base_path = tmp / "selected_base.avif"
            base_path.write_bytes(base_stream)
            base_png = tmp / "selected_base.png"
            _decode_avif(str(base_path), str(base_png))
            original_array = np.asarray(image, dtype=np.uint8)
            base_array = np.asarray(
                Image.open(base_png).convert("RGB"), dtype=np.uint8
            )
            candidates = _quality_gate_task_replacements(
                candidates, original_array, base_array, cfg
            )
            analysis_time += time.perf_counter() - quality_gate_started
            refinement_started = time.perf_counter()
            for candidate in candidates:
                trial = selected_patches + [(candidate.metadata, candidate.payload)]
                trial_size = _fast_container_size(
                    base_stream,
                    (width, height),
                    selected_crf,
                    cfg,
                    trial,
                    scheme,
                )
                if trial_size <= target_bytes:
                    selected_patches = trial
            refinement_time = time.perf_counter() - refinement_started
            print(
                f"  Task ROI refinement: candidates={len(candidates)}, "
                f"selected={len(selected_patches)}, analysis={analysis_time:.2f}s "
                f"({'parallel' if cfg.roi_parallel else 'serial'})"
            )
        elif cfg.roi_enabled and base_budget_left > cfg.header_reserve:
            analysis_started = time.perf_counter()
            base_path = tmp / "selected_base.avif"
            base_path.write_bytes(base_stream)
            base_png = tmp / "selected_base.png"
            base_decode_time = _decode_avif(str(base_path), str(base_png))
            original_array = np.asarray(image, dtype=np.uint8)
            base_array = np.asarray(Image.open(base_png).convert("RGB"), dtype=np.uint8)
            saliency = _model_saliency(image, model, cfg.saliency_max_size)
            candidates = _build_roi_candidates(original_array, base_array, cfg, saliency)
            analysis_time = time.perf_counter() - analysis_started

            refinement_started = time.perf_counter()
            for candidate in candidates:
                trial = selected_patches + [(candidate.metadata, candidate.payload)]
                trial_size = _fast_container_size(
                    base_stream,
                    (width, height),
                    selected_crf,
                    cfg,
                    trial,
                    scheme,
                )
                if trial_size <= target_bytes:
                    selected_patches = trial
            refinement_time = time.perf_counter() - refinement_started
            print(
                f"  Residual ROI refinement: candidates={len(candidates)}, "
                f"selected={len(selected_patches)}, base_decode={base_decode_time:.2f}s"
            )

        if not selected_patches and rate_target_bytes < target_bytes:
            full_budget_attempts = [
                attempt for attempt in attempts if attempt[3] <= target_bytes
            ]
            if full_budget_attempts:
                selected_crf, base_stream, base_container, _ = max(
                    full_budget_attempts, key=lambda item: item[3]
                )
        raw_payload = _pack_fast_payload(
            base_stream, (width, height), selected_crf, cfg, selected_patches
        )
        container, cc_info = wrap_payload(raw_payload, scheme=scheme)  # type: ignore[arg-type]

    if replacement_executor is not None:
        replacement_executor.shutdown(wait=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(container)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    if heatmap_output:
        _save_roi_heatmap(image, selected_patches, heatmap_output)

    elapsed = time.perf_counter() - total_started
    final_bytes = len(container)
    bpp = final_bytes * 8.0 / (width * height)
    print(
        f"Compressed fast stream: {final_bytes:,} B, "
        f"input_file_ratio={source_bytes / max(final_bytes, 1):.3f}x, "
        f"bpp={bpp:.4f}, crf={selected_crf}, ROI_blocks={len(selected_patches)}"
    )
    print(
        f"Compression timing: total={elapsed:.3f}s, AVIF_encode={encode_time:.3f}s, "
        f"proxy={proxy_time:.3f}s, ROI_analysis={analysis_time:.3f}s, "
        f"packing={refinement_time:.3f}s, "
        f"throughput={(width * height / 1e6) / max(elapsed, 1e-9):.3f} MP/s"
    )
    print(
        f"Channel coding: {cc_info.scheme}, overhead={cc_info.overhead_ratio:.2f}x, "
        f"crc32={cc_info.crc32:08x}"
    )
    if cfg.rate_control_mode == "strict" and final_bytes > target_bytes:
        print(
            f"Warning: target requires <= {target_bytes:,} B; "
            f"smallest rate-control attempt produced {final_bytes:,} B"
        )
    elif cfg.rate_control_mode == "single_pass":
        deviation = (final_bytes - target_bytes) / max(target_bytes, 1) * 100.0
        print(f"Soft rate target deviation: {deviation:+.2f}%")
    return output_path


def decompress_fast(input_path: str, output_path: str) -> str:
    """Decode a fast AVIF base layer and apply ordered ROI refinements."""
    started = time.perf_counter()
    with open(input_path, "rb") as stream:
        raw_payload, cc_info = unwrap_payload(stream.read())
    header, base_stream, patches = _unpack_fast_payload(raw_payload)

    with tempfile.TemporaryDirectory(prefix="compress-connect-fast-decode-") as tmp_name:
        tmp = Path(tmp_name)
        base_path = tmp / "base.avif"
        base_path.write_bytes(base_stream)
        base_png = tmp / "base.png"
        base_decode_time = _decode_avif(str(base_path), str(base_png))
        reconstruction = np.asarray(
            Image.open(base_png).convert("RGB"), dtype=np.uint8
        ).copy()
        for metadata, payload in patches:
            _apply_decoded_patch(reconstruction, metadata, payload)

    expected_shape = (int(header["height"]), int(header["width"]))
    if reconstruction.shape[:2] != expected_shape:
        raise ValueError(
            f"decoded AVIF shape {reconstruction.shape[:2]} does not match {expected_shape}"
        )
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    Image.fromarray(reconstruction, mode="RGB").save(output_path)
    elapsed = time.perf_counter() - started
    pixels = expected_shape[0] * expected_shape[1]
    print(
        f"Decompressed fast stream: {output_path} ({expected_shape[1]}x{expected_shape[0]}), "
        f"ROI_blocks={len(patches)}, total={elapsed:.3f}s, "
        f"AVIF_decode={base_decode_time:.3f}s, "
        f"throughput={(pixels / 1e6) / max(elapsed, 1e-9):.3f} MP/s"
    )
    print(
        f"Channel decode: {cc_info.scheme}, payload={cc_info.raw_bytes:,} B, "
        f"coded={cc_info.coded_bytes:,} B"
    )
    return output_path
