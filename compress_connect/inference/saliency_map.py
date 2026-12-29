"""Low-memory full-image saliency inference for training-cache generation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..models.compression_model import CompressionModel
from ..utils.color_transform import rgb_to_ycbcr
from .tiling import (
    ceil_div,
    guarded_image_crop,
    latent_blend_weights,
    stride_aligned_image,
    tile_grid,
)


@torch.no_grad()
def infer_full_allocation_saliency(
    model,
    rgb: np.ndarray,
    config: dict,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stitched allocation saliency and presence at codec latent scale."""
    device = torch.device(device)
    image_h, image_w = rgb.shape[:2]
    model_config = config.get("model", {})
    architecture = str(model_config.get("architecture_version", "v2")).lower()
    latent_stride = int(model_config.get("latent_stride", 16))
    stride = (
        8 if architecture in {"v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"}
        else latent_stride
    )
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255)
    tensor, padded_h, padded_w = stride_aligned_image(
        tensor, image_h, image_w, stride
    )
    latent_h, latent_w = ceil_div(padded_h, stride), ceil_div(padded_w, stride)
    saliency_sum = torch.zeros(1, 1, latent_h, latent_w)
    presence_sum = torch.zeros_like(saliency_sum)
    weights = torch.zeros_like(saliency_sum)
    tiling = config.get("tiling", {})
    tile_size = int(tiling.get("tile_size", 512))
    overlap = int(tiling.get("overlap", 64))
    guard = int(tiling.get("guard_band", 64))
    color = SimpleNamespace(
        color_saliency_kernel=int(
            config.get("model", {}).get("color_saliency_kernel", 5)
        ),
        color_saliency_gain=float(
            config.get("model", {}).get("color_saliency_gain", 0.75)
        ),
    )

    for y0, x0 in tile_grid(padded_h, padded_w, tile_size, overlap):
        if y0 >= image_h or x0 >= image_w:
            continue
        tile_h = min(tile_size, image_h - y0)
        tile_w = min(tile_size, image_w - x0)
        tile, crop_y, crop_x = guarded_image_crop(
            tensor, y0, x0, tile_h, tile_w, padded_h, padded_w, guard
        )
        height, width = tile.shape[-2:]
        batch = torch.zeros(
            1,
            3,
            ceil_div(height, 64) * 64,
            ceil_div(width, 64) * 64,
            device=device,
        )
        batch[0, :, :height, :width] = tile.to(device)
        with torch.autocast(
            device_type="cuda", enabled=device.type == "cuda"
        ):
            components = model.forward_components(batch)
            detail = components["saliency"]
            presence = components.get("presence", detail)
            if architecture in {"v6", "v7"}:
                allocation, _ = CompressionModel._task_color_saliency(
                    color, rgb_to_ycbcr(batch), detail
                )
            else:
                allocation = detail
            target_size = (
                ceil_div(batch.shape[-2], stride),
                ceil_div(batch.shape[-1], stride),
            )
            allocation = F.adaptive_max_pool2d(allocation, target_size)
            presence = F.adaptive_max_pool2d(presence, target_size)

        local_y = crop_y // stride
        local_x = crop_x // stride
        out_y = y0 // stride
        out_x = x0 // stride
        out_h = ceil_div(tile_h, stride)
        out_w = ceil_div(tile_w, stride)
        source = (
            slice(None),
            slice(None),
            slice(local_y, local_y + out_h),
            slice(local_x, local_x + out_w),
        )
        destination = (
            slice(None),
            slice(None),
            slice(out_y, out_y + out_h),
            slice(out_x, out_x + out_w),
        )
        weight = latent_blend_weights(
            out_h,
            out_w,
            out_y,
            out_x,
            latent_h,
            latent_w,
            overlap,
            bool(tiling.get("latent_feather", True)),
            stride,
        )
        saliency_sum[destination] += allocation[source].float().cpu() * weight
        presence_sum[destination] += presence[source].float().cpu() * weight
        weights[destination] += weight

    denominator = weights.clamp_min(1.0)
    return saliency_sum / denominator, presence_sum / denominator
