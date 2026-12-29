"""Low-resolution chroma side information for color preservation."""

from __future__ import annotations

from typing import Any
import zlib

import numpy as np
import torch
import torch.nn.functional as F

from .tiling import ceil_div


def rgb_to_ycbcr_tensor(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb_tensor(x: torch.Tensor) -> torch.Tensor:
    y, cb, cr = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.cat([r, g, b], dim=1)


def build_color_sideinfo(
    img: torch.Tensor,
    config: dict[str, Any],
    img_h: int,
    img_w: int,
) -> dict[str, Any] | None:
    side_cfg = config.get("color_sideinfo", {})
    if not side_cfg.get("enabled", False):
        return None
    stride = int(side_cfg.get("stride", 16))
    if stride <= 0:
        raise ValueError("color_sideinfo.stride must be positive")
    strength = float(side_cfg.get("strength", 0.85))
    zlib_level = int(side_cfg.get("zlib_level", 6))
    guide_h = ceil_div(img_h, stride)
    guide_w = ceil_div(img_w, stride)
    ycbcr = rgb_to_ycbcr_tensor(img.unsqueeze(0))
    chroma = F.interpolate(ycbcr[:, 1:3], size=(guide_h, guide_w), mode="area")
    chroma_u8 = (
        chroma.clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    raw = chroma_u8.tobytes()
    coded = zlib.compress(raw, level=zlib_level)
    return {
        "version": 1,
        "mode": "ycbcr_chroma",
        "stride": stride,
        "shape": [2, guide_h, guide_w],
        "dtype": "uint8",
        "strength": max(0.0, min(1.0, strength)),
        "raw_bytes": len(raw),
        "coded_bytes": len(coded),
        "data": coded,
    }


def apply_color_sideinfo(
    recon: torch.Tensor,
    sideinfo: dict[str, Any] | None,
) -> torch.Tensor:
    if not sideinfo or sideinfo.get("mode") != "ycbcr_chroma":
        return recon
    c, h, w = map(int, sideinfo["shape"])
    if c != 2:
        return recon
    raw = zlib.decompress(sideinfo["data"])
    arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(1, c, h, w)
    guide = torch.from_numpy(arr).to(device=recon.device, dtype=recon.dtype) / 255.0
    guide = F.interpolate(guide, size=recon.shape[-2:], mode="bilinear", align_corners=False)
    ycbcr = rgb_to_ycbcr_tensor(recon)
    strength = float(sideinfo.get("strength", 1.0))
    ycbcr[:, 1:3] = (1.0 - strength) * ycbcr[:, 1:3] + strength * guide
    return ycbcr_to_rgb_tensor(ycbcr).clamp(0.0, 1.0)
