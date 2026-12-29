"""Evaluation metrics for image compression.

- PSNR: Peak Signal-to-Noise Ratio (dB)
- MS-SSIM: Multi-Scale Structural Similarity
- BPP: Bits Per Pixel
"""

import math

import torch
import torch.nn.functional as F


def compute_psnr(img1: torch.Tensor, img2: torch.Tensor,
                 max_val: float = 1.0) -> torch.Tensor:
    """Compute PSNR between two image tensors.

    Args:
        img1, img2: [B, C, H, W] or [C, H, W] tensors in [0, max_val]
        max_val: maximum pixel value (1.0 for normalized, 255.0 for uint8)
    Returns:
        psnr: scalar tensor in dB
    """
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return torch.tensor(float('inf'), device=img1.device)
    return 20.0 * math.log10(max_val) - 10.0 * torch.log10(mse)


def compute_msssim(img1: torch.Tensor, img2: torch.Tensor,
                   data_range: float = 1.0) -> torch.Tensor:
    """Compute MS-SSIM between two images.

    Uses pytorch_msssim if available, otherwise falls back to a simple
    multi-scale SSIM approximation.

    Args:
        img1, img2: [B, 3, H, W] tensors
        data_range: value range (1.0 for [0,1], 255.0 for [0,255])
    Returns:
        ms_ssim: scalar tensor in [0, 1]
    """
    try:
        from pytorch_msssim import ms_ssim
        return ms_ssim(img1, img2, data_range=data_range)
    except ImportError:
        # Fallback: simple SSIM
        return _simple_ssim(img1, img2, data_range=data_range)


def _simple_ssim(img1: torch.Tensor, img2: torch.Tensor,
                 data_range: float = 1.0,
                 window_size: int = 11) -> torch.Tensor:
    """Simple SSIM fallback implementation."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    # Create Gaussian window
    sigma = 1.5
    gauss = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    gauss = torch.exp(-0.5 * (gauss / sigma) ** 2)
    gauss = gauss / gauss.sum()
    gauss = gauss[:, None] * gauss[None, :]
    gauss = gauss.expand(img1.size(1), 1, window_size, window_size).to(img1.device)

    # Compute means
    mu1 = F.conv2d(img1, gauss, groups=img1.size(1), padding=window_size//2)
    mu2 = F.conv2d(img2, gauss, groups=img2.size(1), padding=window_size//2)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    # Compute variances
    sigma1_sq = F.conv2d(img1 * img1, gauss, groups=img1.size(1),
                         padding=window_size//2) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, gauss, groups=img2.size(1),
                         padding=window_size//2) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, gauss, groups=img1.size(1),
                       padding=window_size//2) - mu1_mu2

    # SSIM formula
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return ssim_map.mean()


def compute_bpp(likelihoods: dict, img_shape: tuple) -> torch.Tensor:
    """Compute bits per pixel from likelihood tensors.

    Args:
        likelihoods: dict with 'y' and 'z' likelihood tensors
        img_shape: (H, W) of the original image
    Returns:
        bpp: scalar tensor
    """
    H, W = img_shape
    batch_size = 1
    for likelihood in likelihoods.values():
        if likelihood.ndim > 0:
            batch_size = int(likelihood.shape[0])
            break
    total_bits = 0.0
    for key, likelihood in likelihoods.items():
        bits = -torch.log2(likelihood).sum()
        total_bits = total_bits + bits
    return total_bits / (batch_size * H * W)


class AverageMeter:
    """Track running averages of scalar metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)
