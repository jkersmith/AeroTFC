"""Image output and diagnostic visualization helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image


def save_image(tensor: torch.Tensor, path: str) -> None:
    TF.to_pil_image(tensor.squeeze(0).detach().cpu().clamp(0, 1)).save(path)


def save_heatmap_overlay(image: Image.Image, saliency: torch.Tensor, path: str) -> None:
    img = np.asarray(image.convert("RGB"), dtype=np.float32)
    sal = F.interpolate(
        saliency.float().cpu(),
        size=(img.shape[0], img.shape[1]),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    sal = np.clip(sal, 0.0, 1.0)
    heat = np.zeros_like(img)
    heat[..., 0] = sal * 255.0
    heat[..., 2] = (1.0 - sal) * 255.0
    overlay = np.clip(img * 0.55 + heat * 0.45, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(path)


def save_mask_overlay(image: Image.Image, hot_mask: torch.Tensor, path: str) -> None:
    img = np.asarray(image.convert("RGB"), dtype=np.float32)
    mask = F.interpolate(
        hot_mask.float().cpu(),
        size=(img.shape[0], img.shape[1]),
        mode="nearest",
    )[0, 0].numpy()
    hot = np.zeros_like(img)
    hot[..., 0] = 255.0
    cold = np.zeros_like(img)
    cold[..., 2] = 255.0
    overlay_color = hot * mask[..., None] + cold * (1.0 - mask[..., None])
    overlay = np.clip(img * 0.62 + overlay_color * 0.38, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(path)
