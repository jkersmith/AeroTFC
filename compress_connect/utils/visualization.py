"""Visualization utilities for compression results.

- Side-by-side original vs reconstructed comparisons
- Saliency map heatmap overlays
- TensorBoard integration for training monitoring
"""

import io

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image


def tensor_to_numpy(img_tensor: torch.Tensor) -> np.ndarray:
    """Convert [C, H, W] or [B, C, H, W] tensor to HWC numpy uint8.

    Handles both batched and unbatched, [0,1] or [0,255] ranges.
    """
    if img_tensor.dim() == 4:
        img_tensor = img_tensor[0]  # Take first image
    img = img_tensor.detach().cpu().float()
    # Clamp to [0,1] then convert to [0,255]
    img = torch.clamp(img, 0.0, 1.0)
    img = (img * 255.0).byte()
    img = img.permute(1, 2, 0).numpy()
    return img


def visualize_reconstruction(original: torch.Tensor,
                             reconstructed: torch.Tensor,
                             diff_amplify: float = 5.0) -> np.ndarray:
    """Create side-by-side: original | reconstructed | amplified difference.

    Args:
        original: [C, H, W] or [B, C, H, W] tensor
        reconstructed: same shape as original
        diff_amplify: multiplier for difference visualization
    Returns:
        combined: H x (3W) numpy uint8 array
    """
    orig = tensor_to_numpy(original)
    recon = tensor_to_numpy(reconstructed)

    # Amplified difference
    diff = np.abs(orig.astype(np.float32) - recon.astype(np.float32))
    diff = np.clip(diff * diff_amplify, 0, 255).astype(np.uint8)

    # Concatenate horizontally
    combined = np.concatenate([orig, recon, diff], axis=1)
    return combined


def visualize_saliency_map(image: torch.Tensor,
                           saliency: torch.Tensor,
                           alpha: float = 0.5) -> np.ndarray:
    """Overlay saliency heatmap on image.

    Args:
        image: [C, H, W] tensor in [0, 1]
        saliency: [1, H_s, W_s] saliency map in [0, 1]
        alpha: blending factor (0 = image only, 1 = saliency only)
    Returns:
        overlay: H_s x W_s x 3 numpy uint8
    """
    img = tensor_to_numpy(image)

    # Resize image to match saliency resolution
    img_pil = Image.fromarray(img)
    img_pil = img_pil.resize(
        (saliency.shape[-1], saliency.shape[-2]),
        Image.LANCZOS
    )
    img = np.array(img_pil, dtype=np.float32)

    # Saliency heatmap (red = high importance, blue = low)
    s = saliency.detach().cpu().float()
    if s.dim() == 4:
        s = s[0, 0]
    elif s.dim() == 3:
        s = s[0]
    s_np = s.numpy()

    # Create heatmap: [0,1] -> [0,255] in red channel
    heatmap = np.zeros((s_np.shape[0], s_np.shape[1], 3), dtype=np.float32)
    heatmap[:, :, 0] = s_np * 255.0  # Red for hot regions
    heatmap[:, :, 2] = (1.0 - s_np) * 255.0  # Blue for cold regions

    # Blend
    overlay = img * (1.0 - alpha) + heatmap * alpha
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    return overlay


def fig_to_tensorboard(figure) -> np.ndarray:
    """Convert matplotlib figure to numpy array for TensorBoard."""
    buf = io.BytesIO()
    figure.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf).convert('RGB')
    return np.array(img)


def log_to_tensorboard(writer, tag: str, metrics: dict, step: int):
    """Log training metrics to TensorBoard.

    Args:
        writer: SummaryWriter instance
        tag: metric group tag (e.g., 'train', 'val')
        metrics: dict of name -> scalar value
        step: global step
    """
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            writer.add_scalar(f'{tag}/{name}', value, step)


def log_images_to_tensorboard(writer, tag: str,
                              original: torch.Tensor,
                              reconstructed: torch.Tensor,
                              saliency: torch.Tensor = None,
                              step: int = 0):
    """Log image comparisons to TensorBoard.

    Args:
        writer: SummaryWriter
        tag: image group tag
        original: [B, 3, H, W] tensor
        reconstructed: [B, 3, H, W] tensor
        saliency: [B, 1, H/8, W/8] tensor (optional)
        step: global step
    """
    # Log original
    orig_np = tensor_to_numpy(original)
    writer.add_image(f'{tag}/original', orig_np, step, dataformats='HWC')

    # Log reconstruction
    recon_np = tensor_to_numpy(reconstructed)
    writer.add_image(f'{tag}/reconstruction', recon_np, step, dataformats='HWC')

    # Log comparison
    comparison = visualize_reconstruction(original, reconstructed)
    writer.add_image(f'{tag}/comparison', comparison, step, dataformats='HWC')

    # Log saliency if available
    if saliency is not None:
        sal_overlay = visualize_saliency_map(original, saliency)
        writer.add_image(f'{tag}/saliency', sal_overlay, step, dataformats='HWC')
