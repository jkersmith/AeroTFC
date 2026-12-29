"""Tile planning and blending utilities for image compression inference."""

from __future__ import annotations

import torch
import torch.nn.functional as F


LATENT_STRIDE = 8
DIVISOR = 64
DEFAULT_TILE_SIZE = 256
DEFAULT_OVERLAP = 32


def ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def tile_grid(img_h: int, img_w: int, tile_size: int, overlap: int) -> list[tuple[int, int]]:
    step = tile_size - overlap
    positions = []
    for y in range(0, img_h, step):
        for x in range(0, img_w, step):
            y0 = min(y, img_h - tile_size) if y + tile_size > img_h else y
            x0 = min(x, img_w - tile_size) if x + tile_size > img_w else x
            positions.append((max(0, y0), max(0, x0)))
    return list(dict.fromkeys(positions))


def validate_tiling(
    tile_size: int,
    overlap: int,
    guard_band: int,
    latent_stride: int = LATENT_STRIDE,
) -> None:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    if guard_band < 0:
        raise ValueError("guard_band must be non-negative")
    for name, value in (
        ("tile_size", tile_size),
        ("overlap", overlap),
        ("guard_band", guard_band),
    ):
        if value % latent_stride != 0:
            raise ValueError(
                f"{name} must be divisible by latent stride {latent_stride}"
            )


def stride_aligned_image(
    img: torch.Tensor,
    img_h: int,
    img_w: int,
    stride: int = LATENT_STRIDE,
) -> tuple[torch.Tensor, int, int]:
    proc_h = ceil_div(img_h, stride) * stride
    proc_w = ceil_div(img_w, stride) * stride
    pad_h = proc_h - img_h
    pad_w = proc_w - img_w
    if pad_h > 0 or pad_w > 0:
        img = F.pad(img.unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect").squeeze(0)
    return img, proc_h, proc_w


def pad_to_divisible(
    img: torch.Tensor,
    divisor: int = DIVISOR,
) -> tuple[torch.Tensor, tuple[int, int]]:
    _, _, h, w = img.shape
    ph = (divisor - h % divisor) % divisor
    pw = (divisor - w % divisor) % divisor
    if ph > 0 or pw > 0:
        img = F.pad(img, (0, pw, 0, ph), mode="reflect")
    return img, (h, w)


def guarded_image_crop(
    img: torch.Tensor,
    y0: int,
    x0: int,
    th: int,
    tw: int,
    img_h: int,
    img_w: int,
    guard_band: int,
) -> tuple[torch.Tensor, int, int]:
    ext_y0 = max(0, y0 - guard_band)
    ext_x0 = max(0, x0 - guard_band)
    ext_y1 = min(img_h, y0 + th + guard_band)
    ext_x1 = min(img_w, x0 + tw + guard_band)
    crop = img[:, ext_y0:ext_y1, ext_x0:ext_x1]
    return crop, y0 - ext_y0, x0 - ext_x0


def feather_weights(tile_h: int, tile_w: int, overlap: int) -> torch.Tensor:
    if overlap <= 0 or tile_h <= overlap * 2 or tile_w <= overlap * 2:
        return torch.ones(tile_h, tile_w)
    y = torch.ones(tile_h)
    x = torch.ones(tile_w)
    ramp = torch.linspace(0.0, 1.0, overlap)
    y[:overlap] = ramp
    y[-overlap:] = ramp.flip(0)
    x[:overlap] = ramp
    x[-overlap:] = ramp.flip(0)
    return y[:, None] * x[None, :]


def edge_aware_feather(
    tile_h: int,
    tile_w: int,
    y0: int,
    x0: int,
    img_h: int,
    img_w: int,
    overlap: int,
    device: torch.device | str,
) -> torch.Tensor:
    weights = feather_weights(tile_h, tile_w, overlap)
    if overlap > 0:
        if y0 == 0:
            weights[:overlap, :] = 1.0
        if x0 == 0:
            weights[:, :overlap] = 1.0
        if y0 + tile_h >= img_h:
            weights[-overlap:, :] = 1.0
        if x0 + tile_w >= img_w:
            weights[:, -overlap:] = 1.0
    return weights.to(device)


def latent_blend_weights(
    lth: int,
    ltw: int,
    ly0: int,
    lx0: int,
    latent_h: int,
    latent_w: int,
    overlap: int,
    enabled: bool,
    latent_stride: int = LATENT_STRIDE,
) -> torch.Tensor:
    latent_overlap = (
        max(1, ceil_div(overlap, latent_stride))
        if enabled and overlap > 0
        else 0
    )
    return edge_aware_feather(
        lth,
        ltw,
        ly0,
        lx0,
        latent_h,
        latent_w,
        latent_overlap,
        device="cpu",
    ).unsqueeze(0).unsqueeze(0)
