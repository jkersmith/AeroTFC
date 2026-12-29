"""SDRF-Net neural backend: full latent-codec compression pipeline.

This module implements the complete SDRF-Net compression path:
  - SaliencyNet -> budgeted task-scalable analysis transform
  - Global base plus optional pre-encoding sparse detail support
  - Non-uniform quantization and conditional rANS entropy coding
  - Full-latent entropy coding with single-pass or strict rate control
  - Guard-band tiling with latent feathering for large images

Use --backend neural to invoke this path; --backend fast uses the SDRF-Net
saliency student with AV1+JPEG ROI for production deployment.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from ..allocation import contextual_priority_score
from ..channel_coding import unwrap_payload, wrap_payload
from ..compression.conditional_rans import (
    ConditionalRansCodec,
    SparseConditionalRansCodec,
    UniformConditionalRansCodec,
)
from ..compression.checkerboard_rans import CheckerboardConditionalRansCodec
from ..compression.split_semantic_rans import SplitSemanticRansCodec
from ..compression.nonuniform_quantization import build_hot_mask, NonUniformLatentCodec
from ..models import CompressionModel
from ..models.task_split_hyperprior_codec import packed_task_mask
from ..system_model import estimate_end_to_end_delay
from .color_sideinfo import apply_color_sideinfo, build_color_sideinfo
from .compact_container import MAGIC as COMPACT_MAGIC, encode_compact, decode_compact
from .rate_control import (
    channel_scheme as resolve_channel_scheme,
    make_qconfig,
    qconfig_from_stats,
    rate_control_mode,
    rate_control_candidates,
    single_pass_qconfig,
)
from .saliency_map import infer_full_allocation_saliency
from .tiling import (
    DEFAULT_OVERLAP,
    DEFAULT_TILE_SIZE,
    DIVISOR,
    LATENT_STRIDE,
    ceil_div,
    edge_aware_feather,
    guarded_image_crop,
    latent_blend_weights,
    pad_to_divisible,
    stride_aligned_image,
    tile_grid,
    validate_tiling,
)
from .visualization import save_image, save_mask_overlay


PAYLOAD_VERSION = 4
PREVIOUS_PAYLOAD_VERSION = 3
LEGACY_PAYLOAD_VERSION = 2


@torch.no_grad()
def compress_tiled(
    model: CompressionModel,
    input_path: str | np.ndarray,
    output_path: str | None,
    config: dict[str, Any],
    device: str = "cuda",
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    guard_band: int = 0,
    latent_feather: bool = True,
    channel_scheme: str | None = None,
    heatmap_output: str | None = None,
    bandwidth_bps: float | None = None,
    packet_error_rate: float | None = None,
    target_ratio: float | None = None,
    disable_rate_control: bool = False,
    hot_eligible_mask: torch.Tensor | np.ndarray | None = None,
    tile_positions: list[tuple[int, int]] | None = None,
) -> str | bytes:
    """Compress a file or RGB uint8 array; None output returns complete bytes."""
    latent_stride = int(getattr(model, "latent_stride", LATENT_STRIDE))
    validate_tiling(tile_size, overlap, guard_band, latent_stride)
    in_memory = isinstance(input_path, np.ndarray)
    if in_memory:
        if input_path.dtype != np.uint8 or input_path.ndim != 3 or input_path.shape[2] != 3:
            raise ValueError("in-memory input must be HxWx3 RGB uint8")
        pil_img = Image.fromarray(input_path)
    else:
        pil_img = Image.open(input_path).convert("RGB")
    img_w, img_h = pil_img.size
    img = TF.to_tensor(pil_img)
    img_proc, proc_h, proc_w = stride_aligned_image(
        img, img_h, img_w, stride=latent_stride
    )
    v4_qconfig = None
    if model.architecture_version in {
        "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
    }:
        v4_qconfig = make_qconfig(config)
        requested_mode = rate_control_mode(
            config, disabled=disable_rate_control
        )
        if requested_mode == "strict":
            raise ValueError(
                "Neural Hyperprior models support single-pass rate control only. "
                "Set rate_control.mode=single_pass."
            )
        v4_qconfig = single_pass_qconfig(v4_qconfig, config)
        configured_backend = str(
            config.get("entropy_model", {}).get("codec", "")
        ).lower()
        required_backend = (
            SplitSemanticRansCodec.codec_name
            if model.architecture_version in {"v13", "v14", "v15", "v16"}
            else (
                CheckerboardConditionalRansCodec.codec_name
                if model.architecture_version in {"v10", "v11", "v12"}
                else (
                    UniformConditionalRansCodec.codec_name
                    if model.architecture_version == "v21"
                    else (
                        ConditionalRansCodec.codec_name
                        if model.architecture_version == "v9"
                        else SparseConditionalRansCodec.codec_name
                    )
                )
            )
        )
        if configured_backend != required_backend:
            raise ValueError(
                f"{model.architecture_version.upper()} requires "
                f"entropy_model.codec={required_backend!r}"
            )

    positions = [
        (y0, x0)
        for y0, x0 in tile_grid(proc_h, proc_w, tile_size, overlap)
        if y0 < img_h and x0 < img_w
    ]
    if tile_positions is not None:
        from .adaptive_tiling import validate_positions
        positions = validate_positions(
            tile_positions, img_h, img_w, tile_size, overlap, latent_stride
        )
    print(
        f"Image: {img_w}x{img_h} -> {len(positions)} tiles "
        f"({tile_size}x{tile_size}, overlap={overlap}, guard={guard_band}, "
        f"latent_feather={latent_feather})"
    )
    if proc_h != img_h or proc_w != img_w:
        print(f"Internal stride-aligned canvas: {proc_w}x{proc_h}")

    m = model.M_latent
    n = model.N_hyper
    latent_h = proc_h // latent_stride
    latent_w = proc_w // latent_stride
    is_v10 = model.architecture_version in {"v10", "v11", "v12", "v13", "v14", "v15", "v16"}
    has_h8_guidance = is_v10 or model.architecture_version == "v21"
    allocation_stride = 8 if has_h8_guidance else latent_stride
    allocation_h = proc_h // allocation_stride
    allocation_w = proc_w // allocation_stride
    encode_batch = int(
        config.get("performance", {}).get("encode_batch_size", 4)
    )
    if encode_batch < 1:
        raise ValueError("performance.encode_batch_size must be positive")
    decode_batch = int(
        config.get("performance", {}).get("decode_batch_size", encode_batch)
    )
    if decode_batch < 1:
        raise ValueError("performance.decode_batch_size must be positive")
    use_amp = bool(config.get("performance", {}).get("use_amp", True))
    global_cfg = config.get("tiling", {}).get("global_saliency", {})
    if not isinstance(global_cfg, dict):
        raise ValueError("tiling.global_saliency must be a mapping")
    use_global_saliency = (
        v4_qconfig is not None
        and bool(global_cfg.get("enabled", False))
    )
    use_external_eligibility = hot_eligible_mask is not None
    use_v8_prepass = (
        model.architecture_version in {"v8", "v9", "v10", "v11", "v21"}
        and (use_global_saliency or use_external_eligibility)
    )
    use_deferred_allocation = (
        (use_global_saliency or use_external_eligibility)
        and not use_v8_prepass
    )
    if use_deferred_allocation:
        if model.architecture_version not in {"v6", "v7"}:
            raise ValueError(
                "deferred global saliency allocation currently requires V6/V7"
            )
        if use_global_saliency and str(
            global_cfg.get("mode", "deferred_one_pass")
        ).lower() != (
            "deferred_one_pass"
        ):
            raise ValueError(
                "tiling.global_saliency.mode must be 'deferred_one_pass'"
            )
    t0 = time.perf_counter()

    prepass_saliency = None
    prepass_ranking = None
    prepass_hot_mask = None
    if use_v8_prepass:
        prepass_mode = str(global_cfg.get("mode", "global_prepass")).lower()
        if prepass_mode not in {"global_prepass", "native_tiled_prepass"}:
            raise ValueError(
                "tiling.global_saliency.mode must be 'global_prepass' or "
                "'native_tiled_prepass' for V8-V11"
            )
        if prepass_mode == "native_tiled_prepass":
            padded_rgb = (
                img_proc.permute(1, 2, 0).mul(255.0).round()
                .clamp(0, 255).to(torch.uint8).cpu().numpy()
            )
            raw_saliency, native_presence = infer_full_allocation_saliency(
                model.saliency_net, padded_rgb, config, device
            )
            prepass_saliency = F.interpolate(
                raw_saliency.float(),
                size=(allocation_h, allocation_w),
                mode="bilinear",
                align_corners=False,
            ).cpu()
            prepass_ranking = prepass_saliency
            if is_v10:
                prepass_ranking = contextual_priority_score(
                    prepass_ranking,
                    context_cells=model.allocation_context_cells,
                    context_weight=model.allocation_context_weight,
                )
            scan_presence = F.interpolate(
                native_presence.float(),
                size=(allocation_h, allocation_w),
                mode="bilinear",
                align_corners=False,
            ).cpu()
            scan_description = f"native_tiles={len(positions)}"
            del padded_rgb, raw_saliency, native_presence
        else:
            max_size = max(64, int(global_cfg.get("max_size", 1536)))
            scale = min(1.0, max_size / float(max(proc_h, proc_w)))
            scan_h = max(64, ceil_div(int(round(proc_h * scale)), 16) * 16)
            scan_w = max(64, ceil_div(int(round(proc_w * scale)), 16) * 16)
            scan = F.interpolate(
                img_proc.unsqueeze(0),
                size=(scan_h, scan_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).to(device)
            scan_amp = (
                bool(config.get("performance", {}).get("use_amp", True))
                and str(device).startswith("cuda")
                and torch.cuda.is_available()
            )
            with torch.amp.autocast("cuda") if scan_amp else nullcontext():
                scan_outputs = model.predict_allocation_saliency(scan)
            prepass_saliency = F.interpolate(
                scan_outputs["saliency_detail"].float(),
                size=(allocation_h, allocation_w),
                mode="bilinear",
                align_corners=False,
            ).cpu()
            prepass_ranking = F.interpolate(
                scan_outputs["allocation_saliency_detail"].float(),
                size=(allocation_h, allocation_w),
                mode="bilinear",
                align_corners=False,
            ).cpu()
            scan_presence = (
                F.interpolate(
                    scan_outputs["saliency_presence"].float(),
                    size=(allocation_h, allocation_w),
                    mode="bilinear",
                    align_corners=False,
                ).cpu()
                if scan_outputs.get("saliency_presence") is not None else None
            )
            scan_description = f"scan={scan_w}x{scan_h}"
        eligible = None
        if use_external_eligibility:
            if isinstance(hot_eligible_mask, np.ndarray):
                eligible = torch.tensor(np.array(hot_eligible_mask, copy=True)).float()
            else:
                eligible = hot_eligible_mask.detach().float().cpu()
            if eligible.dim() == 2:
                eligible = eligible.unsqueeze(0).unsqueeze(0)
            elif eligible.dim() == 3:
                eligible = eligible.unsqueeze(1)
            if eligible.dim() != 4 or eligible.shape[1] != 1:
                raise ValueError(
                    "hot_eligible_mask must have shape [H,W], [B,H,W], or "
                    "[B,1,H,W]"
                )
            eligible = F.interpolate(
                eligible, size=(allocation_h, allocation_w), mode="nearest"
            ) >= 0.5
        elif scan_presence is not None:
            eligible = scan_presence >= model.saliency_presence_threshold
        assert prepass_ranking is not None
        prepass_hot_mask = build_hot_mask(
            prepass_ranking, v4_qconfig, eligible_mask=eligible
        )
        print(
            "Global saliency prepass: "
            f"{scan_description}, "
            f"selected={prepass_hot_mask.float().mean().item():.4f}, passes=1"
        )
        if prepass_mode == "global_prepass":
            del scan, scan_outputs

    pad_latent = ceil_div(DIVISOR, latent_stride) + 2
    full_y = torch.zeros(1, m, latent_h + pad_latent, latent_w + pad_latent)
    full_s = torch.zeros(1, 1, latent_h + pad_latent, latent_w + pad_latent)
    full_hot = (
        torch.zeros_like(full_s)
        if v4_qconfig is not None and not is_v10 else None
    )
    pad_allocation = ceil_div(DIVISOR, allocation_stride) + 2
    full_task_hot = (
        torch.zeros(
            1, 1,
            allocation_h + pad_allocation,
            allocation_w + pad_allocation,
        )
        if is_v10 else None
    )
    full_task_w = torch.zeros_like(full_task_hot) if is_v10 else None
    full_presence = (
        torch.zeros_like(full_s)
        if use_global_saliency and not use_v8_prepass else None
    )
    full_y_w = torch.zeros(1, 1, latent_h + pad_latent, latent_w + pad_latent)
    tile_info: list[dict[str, int]] = []

    # ---- batched tile encoding with optional FP16 AMP ----
    batch_tiles: list[torch.Tensor] = []
    batch_meta: list[dict] = []
    _amp_active = (
        use_amp
        and str(device).startswith("cuda")
        and torch.cuda.is_available()
    )

    def _flush_batch():
        """Encode accumulated tiles as a single batched forward pass."""
        nonlocal batch_tiles, batch_meta, encode_batch
        if not batch_tiles:
            return

        # Pad all tiles to a common max size (divisor-aligned).
        # batch_tiles are 3-D tensors (C, H, W); stacked shapes differ at edges.
        max_h = max(t.shape[1] for t in batch_tiles)
        max_w = max(t.shape[2] for t in batch_tiles)
        max_h = ((max_h + DIVISOR - 1) // DIVISOR) * DIVISOR
        max_w = ((max_w + DIVISOR - 1) // DIVISOR) * DIVISOR

        batch = torch.zeros(len(batch_tiles), 3, max_h, max_w, device=device)
        for i, t in enumerate(batch_tiles):
            _, th, tw = t.shape
            batch[i, :, :th, :tw] = t.to(device)

        batch_external_saliency = None
        batch_hot_mask = None
        if use_v8_prepass:
            assert prepass_saliency is not None and prepass_hot_mask is not None
            batch_external_saliency = torch.zeros(
                len(batch_tiles), 1, max_h // allocation_stride,
                max_w // allocation_stride, device=device,
            )
            batch_hot_mask = torch.zeros_like(batch_external_saliency)
            for i, meta in enumerate(batch_meta):
                ext_ly0 = meta["ext_y0"] // allocation_stride
                ext_lx0 = meta["ext_x0"] // allocation_stride
                ext_lh = ceil_div(meta["crop_h"], allocation_stride)
                ext_lw = ceil_div(meta["crop_w"], allocation_stride)
                batch_external_saliency[
                    i:i + 1, :, :ext_lh, :ext_lw
                ] = prepass_saliency[
                    :, :, ext_ly0:ext_ly0 + ext_lh,
                    ext_lx0:ext_lx0 + ext_lw,
                ].to(device)
                batch_hot_mask[
                    i:i + 1, :, :ext_lh, :ext_lw
                ] = prepass_hot_mask[
                    :, :, ext_ly0:ext_ly0 + ext_lh,
                    ext_lx0:ext_lx0 + ext_lw,
                ].to(device)

        amp_ctx = (
            torch.amp.autocast("cuda") if _amp_active else nullcontext()
        )
        try:
            with amp_ctx:
                encoded = model.encode_latent(
                    batch,
                    external_saliency=batch_external_saliency,
                    compute_hyper=False,
                    qconfig=v4_qconfig,
                    hot_mask=batch_hot_mask,
                    defer_hot_mask=use_deferred_allocation,
                )
        except torch.OutOfMemoryError:
            if len(batch_tiles) == 1:
                raise
            retry_tiles = list(batch_tiles)
            retry_meta = list(batch_meta)
            midpoint = max(1, len(retry_tiles) // 2)
            encode_batch = min(encode_batch, midpoint)
            del batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                "Tile encode OOM: retrying with adaptive batch size "
                f"{encode_batch}"
            )
            batch_tiles = retry_tiles[:midpoint]
            batch_meta = retry_meta[:midpoint]
            _flush_batch()
            batch_tiles = retry_tiles[midpoint:]
            batch_meta = retry_meta[midpoint:]
            _flush_batch()
            return
        y_batch = encoded["y"].detach().cpu()
        s_batch = encoded["saliency"].detach().cpu()
        presence_batch = (
            encoded["saliency_presence_latent"].detach().cpu()
            if use_global_saliency
            and encoded.get("saliency_presence_latent") is not None
            else None
        )
        hot_batch = (
            encoded.get("hot_mask").detach().cpu()
            if not use_deferred_allocation
            and encoded.get("hot_mask") is not None
            else None
        )

        for i, meta in enumerate(batch_meta):
            y_tile = y_batch[i:i + 1]
            th, tw = meta["th"], meta["tw"]
            ly0, lx0 = meta["ly0"], meta["lx0"]
            lth, ltw = meta["lth"], meta["ltw"]
            local_ly0 = meta["local_y0"] // latent_stride
            local_lx0 = meta["local_x0"] // latent_stride

            y_crop = y_tile[:, :, local_ly0:local_ly0 + lth, local_lx0:local_lx0 + ltw]
            w_crop = latent_blend_weights(
                lth,
                ltw,
                ly0,
                lx0,
                latent_h,
                latent_w,
                overlap,
                latent_feather,
                latent_stride,
            )
            full_y[:, :, ly0:ly0 + lth, lx0:lx0 + ltw] += y_crop * w_crop
            s_tile = s_batch[i:i + 1]
            s_crop = s_tile[
                :,
                :,
                local_ly0:local_ly0 + lth,
                local_lx0:local_lx0 + ltw,
            ]
            if not use_v8_prepass:
                full_s[:, :, ly0:ly0 + lth, lx0:lx0 + ltw] += (
                    s_crop * w_crop
                )
            if full_presence is not None and presence_batch is not None:
                presence_crop = presence_batch[
                    i:i + 1,
                    :,
                    local_ly0:local_ly0 + lth,
                    local_lx0:local_lx0 + ltw,
                ]
                full_presence[
                    :, :, ly0:ly0 + lth, lx0:lx0 + ltw
                ] += presence_crop * w_crop
            if (
                full_hot is not None and hot_batch is not None
                and not use_v8_prepass
            ):
                hot_crop = hot_batch[
                    i:i + 1, :,
                    local_ly0:local_ly0 + lth,
                    local_lx0:local_lx0 + ltw,
                ]
                full_hot[:, :, ly0:ly0 + lth, lx0:lx0 + ltw] += (
                    hot_crop * w_crop
                )
            if (
                full_task_hot is not None
                and full_task_w is not None
                and hot_batch is not None
                and not use_v8_prepass
            ):
                ay0 = meta["y0"] // allocation_stride
                ax0 = meta["x0"] // allocation_stride
                alth = ceil_div(th, allocation_stride)
                altw = ceil_div(tw, allocation_stride)
                local_ay0 = meta["local_y0"] // allocation_stride
                local_ax0 = meta["local_x0"] // allocation_stride
                task_crop = hot_batch[
                    i:i + 1, :,
                    local_ay0:local_ay0 + alth,
                    local_ax0:local_ax0 + altw,
                ]
                task_weight = F.interpolate(
                    w_crop,
                    size=(alth, altw),
                    mode="bilinear",
                    align_corners=False,
                )
                full_task_hot[:, :, ay0:ay0 + alth, ax0:ax0 + altw] += (
                    task_crop * task_weight
                )
                full_task_w[:, :, ay0:ay0 + alth, ax0:ax0 + altw] += task_weight
            full_y_w[:, :, ly0:ly0 + lth, lx0:lx0 + ltw] += w_crop

            tile_info.append({
                "y0": meta["y0"],
                "x0": meta["x0"],
                "height": th,
                "width": tw,
                "latent_h": lth,
                "latent_w": ltw,
            })

        batch_tiles.clear()
        batch_meta.clear()

    try:
        for y0, x0 in tqdm(positions, desc="Encoding tiles"):
            th = min(tile_size, img_h - y0)
            tw = min(tile_size, img_w - x0)
            tile, local_y0, local_x0 = guarded_image_crop(
                img_proc, y0, x0, th, tw, proc_h, proc_w, guard_band,
            )

            batch_tiles.append(tile)
            batch_meta.append({
                "y0": y0, "x0": x0, "th": th, "tw": tw,
                "ly0": y0 // latent_stride, "lx0": x0 // latent_stride,
                "lth": ceil_div(th, latent_stride),
                "ltw": ceil_div(tw, latent_stride),
                "local_y0": local_y0, "local_x0": local_x0,
                "ext_y0": y0 - local_y0, "ext_x0": x0 - local_x0,
                "crop_h": tile.shape[-2], "crop_w": tile.shape[-1],
            })

            if len(batch_tiles) >= encode_batch:
                _flush_batch()

        _flush_batch()  # remaining tiles
    finally:
        # Break the recursive OOM retry closure before the latent is moved to GPU.
        del _flush_batch

    full_y = full_y[:, :, :latent_h, :latent_w] / full_y_w[:, :, :latent_h, :latent_w].clamp_min(1.0)
    denominator = full_y_w[:, :, :latent_h, :latent_w].clamp_min(1.0)
    if use_v8_prepass:
        assert prepass_saliency is not None and prepass_hot_mask is not None
        if is_v10:
            full_task_hot = prepass_hot_mask
            full_s = F.adaptive_max_pool2d(
                prepass_saliency, (latent_h, latent_w)
            )
            full_hot = F.adaptive_max_pool2d(
                prepass_hot_mask.float(), (latent_h, latent_w)
            ) >= 0.5
        else:
            full_s = prepass_saliency
            full_hot = prepass_hot_mask
    else:
        full_s = full_s[:, :, :latent_h, :latent_w] / denominator
        if is_v10:
            assert full_task_hot is not None and full_task_w is not None
            full_task_hot = (
                full_task_hot[:, :, :allocation_h, :allocation_w]
                / full_task_w[:, :, :allocation_h, :allocation_w].clamp_min(1.0)
            ) >= 0.5
            full_hot = F.adaptive_max_pool2d(
                full_task_hot.float(), (latent_h, latent_w)
            ) >= 0.5
    if use_deferred_allocation:
        eligible = None
        if use_external_eligibility:
            if isinstance(hot_eligible_mask, np.ndarray):
                eligible = torch.tensor(
                    np.array(hot_eligible_mask, copy=True)
                ).float()
            else:
                eligible = hot_eligible_mask.detach().float()
            if eligible.dim() == 2:
                eligible = eligible.unsqueeze(0).unsqueeze(0)
            elif eligible.dim() == 3:
                eligible = eligible.unsqueeze(1)
            if eligible.dim() != 4 or eligible.shape[1] != 1:
                raise ValueError(
                    "hot_eligible_mask must have shape [H,W], [B,H,W], or "
                    "[B,1,H,W]"
                )
            eligible = F.interpolate(
                eligible,
                size=(latent_h, latent_w),
                mode="nearest",
            ) >= 0.5
        elif full_presence is not None:
            full_presence = (
                full_presence[:, :, :latent_h, :latent_w] / denominator
            )
            eligible = (
                full_presence >= model.saliency_presence_threshold
            )
        assert full_hot is not None
        full_hot = build_hot_mask(
            full_s, v4_qconfig, eligible_mask=eligible
        )
        print(
            "Global saliency allocation"
            f" ({'GT-constrained' if use_external_eligibility else 'student'}): "
            f"selected={full_hot.float().mean().item():.4f}, "
            "passes=1"
        )
    elif full_hot is not None:
        full_hot = (
            full_hot[:, :, :latent_h, :latent_w] / denominator
        ) >= 0.5
    if (
        full_hot is not None
        and model.architecture_version in {"v4", "v5", "v6", "v7", "v8"}
    ):
        full_y[:, model.base_channels:] *= full_hot
    if is_v10:
        assert full_task_hot is not None
        task_channel_mask = packed_task_mask(
            full_task_hot,
            model.task_channels_h8,
            target_size=(latent_h, latent_w),
        )
        full_y[:, model.base_channels:] *= task_channel_mask

    qconfig = make_qconfig(config)
    scheme = resolve_channel_scheme(config, channel_scheme)
    input_file_bytes = img_h * img_w * 3 if in_memory else os.path.getsize(input_path)
    rate_cfg = config.get("rate_control", {})
    if target_ratio is None and rate_cfg.get("enabled", False):
        target_ratio = rate_cfg.get("target_ratio_vs_input", None)
    control_mode = rate_control_mode(config, disabled=disable_rate_control)
    target_bytes = (
        int(input_file_bytes / target_ratio)
        if target_ratio and target_ratio > 0
        else None
    )
    strict_search = control_mode == "strict" and target_bytes is not None
    if target_bytes is not None:
        print(
            f"Rate target: input_file={input_file_bytes:,} B, "
            f"target_ratio={target_ratio:.2f}x, target_output={target_bytes:,} B, "
            f"mode={control_mode}"
        )

    color_sideinfo = build_color_sideinfo(img, config, img_h, img_w)
    if color_sideinfo is not None:
        print(
            "Color sideinfo: "
            f"stride={color_sideinfo['stride']}, "
            f"shape={color_sideinfo['shape']}, "
            f"coded={color_sideinfo['coded_bytes']:,} B, "
            f"strength={color_sideinfo['strength']:.2f}"
        )

    entropy_backend = str(
        config.get("entropy_model", {}).get("codec", "legacy-zstd")
    ).lower()

    def build_container(candidate):
        split_streams = None
        if entropy_backend == SplitSemanticRansCodec.codec_name:
            split_streams, q_stats = SplitSemanticRansCodec.encode(
                model.entropy_model,
                model.semantic_entropy_model,
                full_y,
                candidate,
                base_channels=model.base_channels,
                semantic_enabled=model.task_enhancement_enabled,
            )
            y_streams = []
            z_streams = []
            hyper_shape = tuple(split_streams["base"]["hyper_shape"])
            version = PAYLOAD_VERSION
        elif entropy_backend == CheckerboardConditionalRansCodec.codec_name:
            if full_task_hot is None:
                raise ValueError(
                    "checkerboard rANS requires a V10-V12 H/8 task mask"
                )
            y_streams, z_streams, hyper_shape, q_stats = (
                CheckerboardConditionalRansCodec.encode(
                    model.entropy_model,
                    full_y,
                    candidate,
                    task_mask_h8=full_task_hot,
                    base_channels=model.base_channels,
                )
            )
            version = PAYLOAD_VERSION
        elif entropy_backend == SparseConditionalRansCodec.codec_name:
            if full_hot is None:
                raise ValueError("sparse rANS requires a V4-V8 resource mask")
            y_streams, z_streams, hyper_shape, q_stats = (
                SparseConditionalRansCodec.encode(
                    model.entropy_model,
                    full_y,
                    full_s,
                    candidate,
                    base_channels=model.base_channels,
                    hot_mask=full_hot,
                    chroma_channels=model.chroma_channels,
                )
            )
            version = PAYLOAD_VERSION
        elif entropy_backend == UniformConditionalRansCodec.codec_name:
            y_streams, z_streams, hyper_shape, q_stats = (
                UniformConditionalRansCodec.encode(
                    model.entropy_model,
                    full_y,
                    candidate,
                )
            )
            version = PAYLOAD_VERSION
        elif entropy_backend == ConditionalRansCodec.codec_name:
            y_streams, z_streams, hyper_shape, q_stats = (
                ConditionalRansCodec.encode(
                    model.entropy_model,
                    full_y,
                    full_s,
                    candidate,
                    hot_mask=(full_hot if model.architecture_version == "v9" else None),
                )
            )
            version = PAYLOAD_VERSION
        else:
            y_streams, q_stats = NonUniformLatentCodec.encode(
                full_y, full_s, candidate
            )
            z_streams = []
            hyper_shape = (1, n, 0, 0)
            version = LEGACY_PAYLOAD_VERSION
        payload = {
            "version": version,
            "codec": f"sdrf-net/{q_stats['codec']}",
            "entropy_backend": entropy_backend,
            "image_size": {"height": img_h, "width": img_w},
            "tile": {
                "size": tile_size,
                "overlap": overlap,
                "guard_band": guard_band,
                "latent_feather": latent_feather,
                "latent_stride": latent_stride,
                "architecture_version": model.architecture_version,
                "detail_channels": model.detail_channels,
                "base_channels": model.base_channels,
                "chroma_channels": model.chroma_channels,
                "saliency_allocation": (
                    "gt_constrained_global_topk"
                    if use_external_eligibility
                    else (
                        (
                            "native_tiled_global_topk"
                            if prepass_mode == "native_tiled_prepass"
                            else "global_prepass_topk"
                        )
                        if use_v8_prepass
                        else ("global_topk" if use_global_saliency else "tile_topk")
                    )
                ),
                "saliency_passes": 1,
                "saliency_scan_tiles": (
                    len(positions)
                    if use_v8_prepass
                    and prepass_mode == "native_tiled_prepass" else 0
                ),
                "decode_batch_size": decode_batch,
                "decode_use_amp": use_amp,
            },
            "latent_shape": [1, m, latent_h, latent_w],
            "hyper_shape": list(hyper_shape),
            "y_streams": y_streams,
            "z_streams": z_streams,
            "split_streams": split_streams,
            "color_sideinfo": color_sideinfo,
            "tiles": tile_info,
            "quantization": q_stats,
            "model": {
                "M_latent": model.M_latent,
                "N_hyper": model.N_hyper,
                "color_space": model.color_space,
                "bottleneck_type": model.bottleneck_type,
                "latent_stride": latent_stride,
            },
        }
        container_format = config.get("inference", {}).get("container_format", "legacy")
        if container_format == "compact-uniform-v1":
            raw_payload = encode_compact(payload)
        elif container_format == "legacy":
            raw_payload = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            raise ValueError(f"unsupported container format: {container_format}")
        container, cc_info = wrap_payload(raw_payload, scheme=scheme)  # type: ignore[arg-type]
        return container, cc_info, raw_payload, payload, q_stats, candidate

    smallest = None
    best_under_target = None
    candidates = (
        [v4_qconfig]
        if v4_qconfig is not None
        else (
            rate_control_candidates(qconfig, config)
            if strict_search
            else [single_pass_qconfig(qconfig, config)]
        )
    )
    for idx, candidate in enumerate(candidates):
        container, cc_info, raw_payload, payload, q_stats, selected_qconfig = build_container(candidate)
        final_bytes = len(container)
        print(
            f"Rate profile {idx}: final={final_bytes / 1024 / 1024:.2f}MB, "
            f"hot={q_stats['hot_ratio']:.3f}, "
            f"base={q_stats.get('base_symbol_mode', 'bounded')}, "
            f"q=({q_stats['hot_quant_step']},{q_stats['cold_quant_step']}), "
            f"entropy={q_stats.get('entropy_codec', q_stats['codec'])}/"
            f"{q_stats['entropy_encode_seconds']:.3f}s"
        )
        current = (container, cc_info, raw_payload, payload, q_stats, selected_qconfig)
        if smallest is None or final_bytes < len(smallest[0]):
            smallest = current
        if not strict_search:
            best_under_target = current
            break
        if final_bytes <= target_bytes:
            if best_under_target is None or final_bytes > len(best_under_target[0]):
                best_under_target = current

    best = best_under_target if best_under_target is not None else smallest
    assert best is not None
    container, cc_info, raw_payload, payload, q_stats, selected_qconfig = best
    if strict_search:
        selected_bytes = len(container)
        print(
            f"Selected rate profile: final={selected_bytes:,} B, "
            f"target_margin={target_bytes - selected_bytes:,} B"
        )

    if output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(container)

    comp_time = time.perf_counter() - t0
    if heatmap_output:
        # Overlay raw saliency as jet-colormap heatmap on the original image
        save_mask_overlay(pil_img, full_s, heatmap_output)
        print(f"Saliency heatmap: {heatmap_output}")

        if model.architecture_version not in {"v12", "v13", "v14", "v15", "v16", "v21"}:
            # Split semantic models and V21 have no meaningful binary hot/cold
            # allocation mask. V21 uses the heatmap only inside its encoder.
            hot_path = heatmap_output.replace(
                ".png", "_hotmask.png"
            ).replace(".jpg", "_hotmask.png")
            final_hot_mask = (
                full_hot
                if full_hot is not None
                else build_hot_mask(full_s, selected_qconfig)
            )
            save_mask_overlay(pil_img, final_hot_mask, hot_path)
            print(f"Hot/cold mask overlay: {hot_path}")

    file_bytes = len(container)
    raw_rgb_bytes = img_h * img_w * 3
    source_bpp = len(raw_payload) * 8 / (img_h * img_w)
    container_bpp = file_bytes * 8 / (img_h * img_w)
    input_file_ratio = input_file_bytes / max(file_bytes, 1)
    print(
        "Compressed: "
        f"{file_bytes:,} B, ratio={raw_rgb_bytes / max(file_bytes, 1):.2f}x, "
        f"input_file_ratio={input_file_ratio:.2f}x, "
        f"source_bpp={source_bpp:.4f}, container_bpp={container_bpp:.4f}"
    )
    print(
        f"Quantization: hot_ratio={q_stats['hot_ratio']:.3f}, "
        f"hot=INT{q_stats['hot_bits']}/step{q_stats['hot_quant_step']}, "
        f"base={q_stats.get('base_symbol_mode', 'bounded')}/"
        f"step{q_stats['cold_quant_step']}, "
        f"entropy={q_stats.get('entropy_codec', q_stats['codec'])}"
    )
    if strict_search and file_bytes > target_bytes:
        print(
            f"Warning: target_ratio={target_ratio:.2f} requires <= {target_bytes:,} B, "
            f"best profile produced {file_bytes:,} B."
        )
    elif target_bytes is not None:
        deviation = (file_bytes - target_bytes) / max(target_bytes, 1) * 100.0
        print(f"Soft rate target deviation: {deviation:+.2f}%")
    print(
        f"Channel coding: {cc_info.scheme}, overhead={cc_info.overhead_ratio:.2f}x, "
        f"crc32={cc_info.crc32:08x}"
    )
    if bandwidth_bps is not None and packet_error_rate is not None:
        delay = estimate_end_to_end_delay(
            compressed_bytes=file_bytes,
            bandwidth_bps=bandwidth_bps,
            packet_error_rate=packet_error_rate,
            compression_time_s=comp_time,
            decompression_time_s=0.0,
        )
        print(
            f"Estimated T_E2E: {delay:.4f}s "
            f"(B_w={bandwidth_bps:.1f} bps, PER={packet_error_rate:.4f})"
        )
    return output_path if output_path is not None else container


@torch.no_grad()
def decompress_tiled_rgb(
    model: CompressionModel,
    input_path: str | bytes,
    device: str = "cuda",
    *,
    use_amp: bool | None = None,
    decode_batch_size: int | None = None,
) -> np.ndarray:
    """Decode directly to RGB bytes using the existing image rounding rule."""
    t0 = time.perf_counter()
    if isinstance(input_path, bytes):
        container = input_path
    else:
        with open(input_path, "rb") as f:
            container = f.read()
    raw_payload, cc_info = unwrap_payload(container)
    is_compact = raw_payload.startswith(COMPACT_MAGIC)
    payload = decode_compact(raw_payload) if is_compact else pickle.loads(raw_payload)
    if is_compact and (model.architecture_version != "v21"
            or model.M_latent != payload["latent_shape"][1]
            or model.N_hyper != payload["hyper_shape"][1]
            or getattr(model.entropy_model, "universal_dither_enabled", False)
            or getattr(model.entropy_model, "mean_centered_quantization", False)):
        raise ValueError("compact stream and checkpoint profile disagree")
    if payload.get("version") not in {
        LEGACY_PAYLOAD_VERSION,
        PREVIOUS_PAYLOAD_VERSION,
        PAYLOAD_VERSION,
    }:
        raise ValueError(f"unsupported payload version: {payload.get('version')}")

    img_h = int(payload["image_size"]["height"])
    img_w = int(payload["image_size"]["width"])
    overlap = int(payload["tile"]["overlap"])
    guard_band = int(payload.get("tile", {}).get("guard_band", 0))
    latent_stride = int(payload.get("tile", {}).get("latent_stride", LATENT_STRIDE))
    qconfig = qconfig_from_stats(payload.get("quantization", {}))
    entropy_backend = payload.get("entropy_backend", "legacy-zstd")
    if entropy_backend == SplitSemanticRansCodec.codec_name:
        split_streams = payload.get("split_streams")
        if not isinstance(split_streams, dict):
            raise ValueError("split semantic payload is missing its streams")
        stream_quantization = payload.get("quantization", {})
        for key, entropy_model in (
            ("base_mean_centered_quantization", model.entropy_model),
            (
                "semantic_mean_centered_quantization",
                model.semantic_entropy_model,
            ),
        ):
            stream_value = bool(stream_quantization.get(key, False))
            model_value = bool(
                getattr(entropy_model, "mean_centered_quantization", False)
            )
            if stream_value != model_value:
                raise ValueError(
                    "compressed stream and checkpoint disagree on " + key
                )
        full_y = SplitSemanticRansCodec.decode(
            model.entropy_model,
            model.semantic_entropy_model,
            split_streams,
            payload["latent_shape"],
            qconfig,
            base_channels=int(payload["tile"]["base_channels"]),
            device=device,
        )
    elif entropy_backend == SparseConditionalRansCodec.codec_name:
        full_y = SparseConditionalRansCodec.decode(
            model.entropy_model,
            payload["y_streams"],
            payload["z_streams"],
            payload["latent_shape"],
            payload["hyper_shape"],
            qconfig,
            base_channels=int(
                payload.get("tile", {}).get(
                    "base_channels", payload.get("quantization", {}).get(
                        "base_channels", model.base_channels
                    )
                )
            ),
            device=device,
            chroma_channels=int(
                payload.get("tile", {}).get(
                    "chroma_channels", payload.get("quantization", {}).get(
                        "chroma_channels", getattr(model, "chroma_channels", 0)
                    )
                )
            ),
        )
    elif entropy_backend == CheckerboardConditionalRansCodec.codec_name:
        stream_quantization = payload.get("quantization", {})
        stream_dither = bool(stream_quantization.get("universal_dither", False))
        model_dither = bool(getattr(
            model.entropy_model, "universal_dither_enabled", False
        ))
        if stream_dither != model_dither:
            raise ValueError(
                "compressed stream and checkpoint disagree on universal dither"
            )
        full_y = CheckerboardConditionalRansCodec.decode(
            model.entropy_model,
            payload["y_streams"],
            payload["z_streams"],
            payload["latent_shape"],
            payload["hyper_shape"],
            qconfig,
            base_channels=int(payload["tile"]["base_channels"]),
            device=device,
        )
    elif entropy_backend == UniformConditionalRansCodec.codec_name:
        full_y = UniformConditionalRansCodec.decode(
            model.entropy_model,
            payload["y_streams"],
            payload["z_streams"],
            payload["latent_shape"],
            payload["hyper_shape"],
            qconfig,
            device=device,
        )
    elif entropy_backend == ConditionalRansCodec.codec_name:
        stream_quantization = payload.get("quantization", {})
        stream_dither = bool(
            stream_quantization.get("universal_dither", False)
        )
        model_dither = bool(getattr(
            model.entropy_model, "universal_dither_enabled", False
        ))
        if stream_dither != model_dither:
            raise ValueError(
                "compressed stream and checkpoint disagree on universal dither"
            )
        if stream_dither:
            for key, model_value in (
                ("dither_phases", model.entropy_model.dither_phases),
                ("dither_seed", model.entropy_model.dither_seed),
            ):
                if int(stream_quantization.get(key, -1)) != int(model_value):
                    raise ValueError(
                        f"compressed stream and checkpoint disagree on {key}"
                    )
        full_y = ConditionalRansCodec.decode(
            model.entropy_model,
            payload["y_streams"],
            payload["z_streams"],
            payload["latent_shape"],
            payload["hyper_shape"],
            qconfig,
            device=device,
        )
    else:
        full_y = NonUniformLatentCodec.decode(
            payload["y_streams"],
            payload["latent_shape"],
            device=device,
            config=qconfig,
        )

    print(
        f"Channel decode: {cc_info.scheme}, payload={cc_info.raw_bytes:,} B, "
        f"coded={cc_info.coded_bytes:,} B"
    )
    latent_guard = guard_band // max(latent_stride, 1)
    print(
        f"Decompressing {len(payload['tiles'])} tiles -> {img_w}x{img_h} "
        f"(guard={guard_band}, latent_guard={latent_guard})"
    )

    canvas = torch.zeros(3, img_h, img_w, device=device)
    weight = torch.zeros(img_h, img_w, device=device)
    decode_batch_size = max(1, int(decode_batch_size if decode_batch_size is not None
        else payload.get("tile", {}).get("decode_batch_size", 1)))
    decode_use_amp = bool(
        (use_amp if use_amp is not None else payload.get("tile", {}).get("decode_use_amp", False))
        and str(device).startswith("cuda")
        and torch.cuda.is_available()
    )
    jobs_by_shape: dict[tuple[int, int], list[dict]] = {}
    for tile in payload["tiles"]:
        y0 = int(tile["y0"])
        x0 = int(tile["x0"])
        th = int(tile["height"])
        tw = int(tile["width"])
        lth = int(tile["latent_h"])
        ltw = int(tile["latent_w"])
        ly0, lx0 = y0 // latent_stride, x0 // latent_stride
        ey0 = max(0, ly0 - latent_guard)
        ex0 = max(0, lx0 - latent_guard)
        ey1 = min(full_y.shape[-2], ly0 + lth + latent_guard)
        ex1 = min(full_y.shape[-1], lx0 + ltw + latent_guard)
        job = {
            "tile": tile,
            "ly0": ly0,
            "lx0": lx0,
            "ey0": ey0,
            "ex0": ex0,
            "ey1": ey1,
            "ex1": ex1,
        }
        jobs_by_shape.setdefault((ey1 - ey0, ex1 - ex0), []).append(job)

    progress = tqdm(total=len(payload["tiles"]), desc="Decoding tiles")

    def decode_jobs(jobs: list[dict]) -> None:
        nonlocal decode_batch_size
        if not jobs:
            return
        latent_batch = torch.cat([
            full_y[
                :,
                :,
                job["ey0"]:job["ey1"],
                job["ex0"]:job["ex1"],
            ]
            for job in jobs
        ], dim=0)
        amp_context = (
            torch.amp.autocast("cuda") if decode_use_amp else nullcontext()
        )
        try:
            with amp_context:
                reconstructions = model.decode_latent(
                    latent_batch, qconfig=qconfig
                )
        except torch.OutOfMemoryError:
            if len(jobs) == 1:
                raise
            midpoint = max(1, len(jobs) // 2)
            decode_batch_size = min(decode_batch_size, midpoint)
            del latent_batch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                "Tile decode OOM: retrying with adaptive batch size "
                f"{decode_batch_size}"
            )
            decode_jobs(jobs[:midpoint])
            decode_jobs(jobs[midpoint:])
            return

        for index, job in enumerate(jobs):
            tile = job["tile"]
            y0 = int(tile["y0"])
            x0 = int(tile["x0"])
            th = int(tile["height"])
            tw = int(tile["width"])
            crop_y0 = (job["ly0"] - job["ey0"]) * latent_stride
            crop_x0 = (job["lx0"] - job["ex0"]) * latent_stride
            recon = reconstructions[
                index,
                :,
                crop_y0:crop_y0 + th,
                crop_x0:crop_x0 + tw,
            ]
            fw = edge_aware_feather(
                th, tw, y0, x0, img_h, img_w, overlap, device=device
            )
            canvas[:, y0:y0 + th, x0:x0 + tw] += recon * fw
            weight[y0:y0 + th, x0:x0 + tw] += fw
            progress.update(1)

    try:
        for jobs in jobs_by_shape.values():
            for start in range(0, len(jobs), decode_batch_size):
                decode_jobs(jobs[start:start + decode_batch_size])
    finally:
        progress.close()
        # The adaptive OOM retry references this function through its closure.
        # Break that cycle so full_y/canvas/weight are freed on return, even
        # when Python's cyclic GC has not run between service requests.
        del decode_jobs

    canvas = canvas / weight.clamp_min(1e-8)
    out = canvas.unsqueeze(0).clamp(0.0, 1.0)
    out = apply_color_sideinfo(out, payload.get("color_sideinfo"))
    rgb = np.array(TF.to_pil_image(out.squeeze(0).detach().cpu().clamp(0, 1)))
    print(f"Decoded RGB: {img_w}x{img_h}, {time.perf_counter() - t0:.2f}s")
    return rgb


def decompress_tiled(model: CompressionModel, input_path: str, output_path: str,
                     device: str = "cuda") -> str:
    """Compatibility image-file wrapper around the in-memory decoder."""
    rgb = decompress_tiled_rgb(model, input_path, device=device)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    Image.fromarray(rgb).save(output_path)
    return output_path
