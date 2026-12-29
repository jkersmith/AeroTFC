"""Advanced loss functions for learned image compression.

1. RGB <-> YCbCr conversion (ITU-R BT.601, same as JPEG)
2. Channel-weighted distortion loss (prioritize luminance over chrominance)
3. Edge-preservation loss via Sobel gradients (proxy for detection accuracy)
4. NLF (Non-Local Frequency) loss from DSAT 2026 — preserves high-frequency detail
"""

import torch
import torch.nn.functional as F


# -- ITU-R BT.601 color conversion (JPEG/MPEG standard) ------------
def rgb_to_ycbcr(x: torch.Tensor) -> torch.Tensor:
    """RGB [0,1] -> YCbCr, all channels in [0,1]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(x: torch.Tensor) -> torch.Tensor:
    """YCbCr [0,1] -> RGB [0,1]."""
    y, cb, cr = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return torch.cat([r, g, b], dim=1)


def rgb_to_lab(x: torch.Tensor) -> torch.Tensor:
    """Differentiable sRGB to normalized CIE Lab (D65)."""
    rgb = x.float().clamp(0.0, 1.0)
    linear = torch.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055).pow(2.4),
    )
    r, g, b = linear[:, 0:1], linear[:, 1:2], linear[:, 2:3]
    xyz = torch.cat((
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883,
    ), dim=1)
    delta = 6.0 / 29.0
    transformed = torch.where(
        xyz > delta ** 3,
        xyz.clamp_min(1e-9).pow(1.0 / 3.0),
        xyz / (3.0 * delta ** 2) + 4.0 / 29.0,
    )
    fx, fy, fz = transformed[:, 0:1], transformed[:, 1:2], transformed[:, 2:3]
    return torch.cat((
        (116.0 * fy - 16.0) / 100.0,
        500.0 * (fx - fy) / 128.0,
        200.0 * (fy - fz) / 128.0,
    ), dim=1)


# -- Channel-weighted MSE ------------------------------------------
def color_weighted_mse(x, x_hat, y_weight=1.0, cb_weight=0.5, cr_weight=0.5,
                       color_space='rgb'):
    """Channel-weighted MSE. In YCbCr mode: Y weighted higher than Cb/Cr."""
    if color_space == 'ycbcr':
        x_lab = rgb_to_ycbcr(x)
        x_hat_lab = rgb_to_ycbcr(x_hat)
    else:
        x_lab = x
        x_hat_lab = x_hat
    weights = torch.tensor([y_weight, cb_weight, cr_weight],
                           device=x.device).view(1, 3, 1, 1)
    diff = (x_lab - x_hat_lab) ** 2
    return (diff * weights).mean()


def chroma_low_frequency_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    pool_size: int = 16,
) -> torch.Tensor:
    """Preserve low-frequency Cb/Cr content that controls visible hue."""
    chroma = rgb_to_ycbcr(x)[:, 1:3]
    chroma_hat = rgb_to_ycbcr(x_hat)[:, 1:3]
    kernel = max(1, min(int(pool_size), x.shape[-2], x.shape[-1]))
    if kernel > 1:
        chroma = F.avg_pool2d(chroma, kernel, stride=kernel)
        chroma_hat = F.avg_pool2d(chroma_hat, kernel, stride=kernel)
    return F.smooth_l1_loss(chroma_hat, chroma, beta=0.01)


# -- Sobel edge preservation loss ----------------------------------
def sobel_edge_loss(x, x_hat):
    """Edge preservation via Sobel gradient difference.

    Preserves structural edges that object detectors rely on.
    """
    sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                           device=x.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                           device=x.device).view(1, 1, 3, 3)

    def grad_mag(img):
        B, C, H, W = img.shape
        flat = img.reshape(B * C, 1, H, W)
        gx = F.conv2d(flat, sobel_x, padding=1)
        gy = F.conv2d(flat, sobel_y, padding=1)
        return (gx ** 2 + gy ** 2 + 1e-8).sqrt().reshape(B, C, H, W)

    return F.l1_loss(grad_mag(x_hat), grad_mag(x))


# -- NLF (Non-Local Frequency) loss from DSAT 2026 -----------------
def nlf_loss(x, x_hat, alpha=0.5):
    """Non-Local Frequency loss — penalizes frequency-domain differences.

    From DSAT 2026: "Non-local Frequency Loss for Learned Image Compression"
    Higher frequencies get higher weight to preserve fine textures/detail.

    Args:
        x, x_hat: [B, 3, H, W] in [0,1]
        alpha: weight for high-frequency emphasis (0=uniform, 1=max emphasis)
    Returns:
        scalar frequency loss
    """
    # CUDA ComplexHalf FFT support is incomplete and fails for many spatial
    # sizes. Keep this small loss branch in FP32 while the codec and detector
    # remain under mixed precision.
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_float = x.float()
        x_hat_float = x_hat.float()
        X = torch.fft.rfft2(x_float, norm='ortho')
        X_hat = torch.fft.rfft2(x_hat_float, norm='ortho')

        # Frequency weights: higher frequencies get more emphasis
        freq_bins = X.shape[-1]
        weights = 1.0 + alpha * torch.linspace(
            0, 1, freq_bins, device=x.device, dtype=torch.float32
        )
        weights = weights.view(1, 1, 1, freq_bins)

        # Weighted L1 in frequency domain
        diff = (X - X_hat).abs()
        return (diff * weights).mean()


def task_chroma_contrast_loss(
    x: torch.Tensor,
    x_hat: torch.Tensor,
    task_mask: torch.Tensor,
    context_radius: int = 8,
    roi_weight: float = 1.0,
    contrast_weight: float = 2.0,
    edge_weight: float = 0.5,
    lab_weight: float = 0.0,
    luma_edge_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Preserve generic target-local color evidence without favoring one hue.

    The contrast term compares selected target pixels with nearby background in
    Cb/Cr space. It applies equally to any discriminative target color.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        source = rgb_to_ycbcr(x.float())[:, 1:3]
        rebuilt = rgb_to_ycbcr(x_hat.float())[:, 1:3]
        mask = task_mask.float().clamp(0.0, 1.0)
        if mask.shape[-2:] != source.shape[-2:]:
            mask = F.interpolate(mask, size=source.shape[-2:], mode="nearest")

        denominator = (mask.sum() * source.shape[1]).clamp_min(1.0)
        roi = F.smooth_l1_loss(
            rebuilt * mask,
            source * mask,
            beta=0.01,
            reduction="sum",
        ) / denominator

        radius = max(1, int(context_radius))
        kernel = 2 * radius + 1
        background = 1.0 - mask
        background_count = F.avg_pool2d(
            background, kernel, stride=1, padding=radius
        )
        source_context = F.avg_pool2d(
            source * background, kernel, stride=1, padding=radius
        ) / background_count.clamp_min(1e-4)
        rebuilt_context = F.avg_pool2d(
            rebuilt * background, kernel, stride=1, padding=radius
        ) / background_count.clamp_min(1e-4)
        source_contrast = source - source_context
        rebuilt_contrast = rebuilt - rebuilt_context
        contrast = F.smooth_l1_loss(
            rebuilt_contrast * mask,
            source_contrast * mask,
            beta=0.01,
            reduction="sum",
        ) / denominator

        source_dx = source[:, :, :, 1:] - source[:, :, :, :-1]
        source_dy = source[:, :, 1:, :] - source[:, :, :-1, :]
        rebuilt_dx = rebuilt[:, :, :, 1:] - rebuilt[:, :, :, :-1]
        rebuilt_dy = rebuilt[:, :, 1:, :] - rebuilt[:, :, :-1, :]
        mask_dx = torch.maximum(mask[:, :, :, 1:], mask[:, :, :, :-1])
        mask_dy = torch.maximum(mask[:, :, 1:, :], mask[:, :, :-1, :])
        edge_denominator = (
            (mask_dx.sum() + mask_dy.sum()) * source.shape[1]
        ).clamp_min(1.0)
        edge = (
            (rebuilt_dx - source_dx).abs().mul(mask_dx).sum()
            + (rebuilt_dy - source_dy).abs().mul(mask_dy).sum()
        ) / edge_denominator

        source_lab = rgb_to_lab(x.float())
        rebuilt_lab = rgb_to_lab(x_hat.float())
        lab_denominator = (mask.sum() * source_lab.shape[1]).clamp_min(1.0)
        lab = F.smooth_l1_loss(
            rebuilt_lab * mask,
            source_lab * mask,
            beta=0.01,
            reduction="sum",
        ) / lab_denominator

        source_luma = rgb_to_ycbcr(x.float())[:, :1]
        rebuilt_luma = rgb_to_ycbcr(x_hat.float())[:, :1]
        source_luma_dx = source_luma[:, :, :, 1:] - source_luma[:, :, :, :-1]
        source_luma_dy = source_luma[:, :, 1:, :] - source_luma[:, :, :-1, :]
        rebuilt_luma_dx = rebuilt_luma[:, :, :, 1:] - rebuilt_luma[:, :, :, :-1]
        rebuilt_luma_dy = rebuilt_luma[:, :, 1:, :] - rebuilt_luma[:, :, :-1, :]
        luma_edge_denominator = (mask_dx.sum() + mask_dy.sum()).clamp_min(1.0)
        luma_edge = (
            (rebuilt_luma_dx - source_luma_dx).abs().mul(mask_dx).sum()
            + (rebuilt_luma_dy - source_luma_dy).abs().mul(mask_dy).sum()
        ) / luma_edge_denominator

        total = (
            float(roi_weight) * roi
            + float(contrast_weight) * contrast
            + float(edge_weight) * edge
            + float(lab_weight) * lab
            + float(luma_edge_weight) * luma_edge
        )
        return total, {
            "roi_chroma": roi,
            "local_contrast": contrast,
            "chroma_edge": edge,
            "roi_lab": lab,
            "luma_edge": luma_edge,
        }


# -- Detection-aware combined distortion ---------------------------
def _detection_aware_distortion_fp32(
    x, x_hat, y_weight=1.0, cb_weight=0.5,
    cr_weight=0.5, edge_weight=0.1,
    nlf_weight=0.05, color_space='rgb',
    chroma_lowfreq_weight=0.0,
    task_mask=None, mask_weight=2.0,
):
    """Combined: color-weighted MSE + MS-SSIM + edge + NLF frequency loss.

    The edge loss preserves detector-usable structures.
    The NLF loss (DSAT 2026) preserves high-frequency textures.

    Args:
        task_mask: [B, 1, H, W] or None. 1.0 = target region, 0.0 = background.
                   When provided, MSE is spatially weighted by (1 + mask_weight * mask).
        mask_weight: how much extra weight to give target regions (default 2x).
    """
    if task_mask is not None and mask_weight > 0:
        # Spatially-weighted MSE: target regions get (1 + mask_weight) x weight
        if color_space == 'ycbcr':
            x_lab, x_hat_lab = rgb_to_ycbcr(x), rgb_to_ycbcr(x_hat)
        else:
            x_lab, x_hat_lab = x, x_hat
        weights = torch.tensor([y_weight, cb_weight, cr_weight],
                               device=x.device).view(1, 3, 1, 1)
        pixel_diff = (x_lab - x_hat_lab) ** 2
        channel_mse = (pixel_diff * weights).mean(dim=1, keepdim=True)  # [B, 1, H, W]
        spatial_weight = 1.0 + mask_weight * task_mask  # [B, 1, H, W]
        mse = (channel_mse * spatial_weight).mean()
    else:
        mse = color_weighted_mse(x, x_hat, y_weight, cb_weight, cr_weight, color_space)

    edge_loss = sobel_edge_loss(x, x_hat)
    freq_loss = nlf_loss(x, x_hat)
    chroma_loss = chroma_low_frequency_loss(x, x_hat)
    try:
        from pytorch_msssim import ms_ssim
        ms_ssim_val = ms_ssim(x, x_hat, data_range=1.0)
    except Exception:
        ms_ssim_val = torch.tensor(1.0, device=x.device)
    return (
        mse
        + 0.5 * (1.0 - ms_ssim_val)
        + edge_weight * edge_loss
        + nlf_weight * freq_loss
        + chroma_lowfreq_weight * chroma_loss
    )


def detection_aware_distortion(
    x, x_hat, y_weight=1.0, cb_weight=0.5,
    cr_weight=0.5, edge_weight=0.1,
    nlf_weight=0.05, color_space='rgb',
    chroma_lowfreq_weight=0.0,
    task_mask=None, mask_weight=2.0,
):
    """Evaluate numerically sensitive distortion terms in FP32 under AMP."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        return _detection_aware_distortion_fp32(
            x.float(),
            x_hat.float(),
            y_weight=y_weight,
            cb_weight=cb_weight,
            cr_weight=cr_weight,
            edge_weight=edge_weight,
            nlf_weight=nlf_weight,
            chroma_lowfreq_weight=chroma_lowfreq_weight,
            color_space=color_space,
            task_mask=task_mask.float() if task_mask is not None else None,
            mask_weight=mask_weight,
        )
