"""Optional RGB reconstruction from the fixed E28 phase-packed latent."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GELU(),
                                      nn.Conv2d(64, 64, 3, padding=1))

    def forward(self, value):
        return value + self.residual(value)


class VisualPreview(nn.Module):
    """RGB head on the 32 channels immediately after phase recovery."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), ResidualBlock(), ResidualBlock(),
            nn.Conv2d(64, 256, 3, padding=1), nn.PixelShuffle(2), nn.GELU(), ResidualBlock(),
            nn.Conv2d(64, 128, 3, padding=1), nn.PixelShuffle(2), nn.GELU(),
            nn.Conv2d(32, 3, 3, padding=1), nn.Sigmoid(),
        )

    def forward(self, stride_four):
        return self.layers(stride_four)


def recover_phase(dequantized):
    # The 64 compatibility channels belong to the detector interface only.
    return F.pixel_shuffle(dequantized[:, :128], 2)


def quantize_crops(raw, unit_steps, q):
    """Batch form of the deployed CPU FP32 ties-to-even integer lattice."""
    if raw.device.type != 'cpu' or raw.dtype != torch.float32 or unit_steps.dtype != torch.float32:
        raise ValueError('The deployed lattice uses CPU FP32 inputs')
    step = unit_steps * q.reshape(-1, 1, 1, 1)
    rounded = (raw / step).round()
    if not torch.isfinite(rounded).all() or rounded.abs().max() > 32700:
        raise ValueError('Symbol outside the supported int16 range')
    symbols = rounded.to(torch.int16)
    return symbols, symbols.float() * step


def preview_tiles(height, width, core=256, halo=8):
    """Core and extended bounds in stride-four cells, aligned to both shuffles."""
    for top in range(0, height, core):
        bottom = min(height, top + core)
        for left in range(0, width, core):
            right = min(width, left + core)
            yield (top, left, bottom, right, max(0, top - halo), max(0, left - halo),
                   min(height, bottom + halo), min(width, right + halo))


@torch.inference_mode()
def render_preview(head, phase, height, width, core=256):
    """Stitch the valid core of each tile, including its full eight-cell halo."""
    device = next(head.parameters()).device
    h, w = phase.shape[-2:]
    output = torch.empty((1, 3, h * 4, w * 4), device=device, dtype=torch.float32)
    for y, x, bottom, right, ey, ex, eb, er in preview_tiles(h, w, core):
        tile = phase[..., ey:eb, ex:er].to(device, memory_format=torch.channels_last)
        rgb = head(tile)
        output[..., 4*y:4*bottom, 4*x:4*right] = rgb[
            ..., 4*(y-ey):4*(bottom-ey), 4*(x-ex):4*(right-ex)]
    return output[..., :height, :width]


def preview_flops(head, height, width):
    """Convolutions only, including tiled halo work, two operations per MAC."""
    flops = 0
    for _, _, _, _, ey, ex, eb, er in preview_tiles((height+63)//64*16, (width+63)//64*16):
        pixels = (eb - ey) * (er - ex)
        for layer in head.layers:
            if isinstance(layer, nn.Conv2d):
                flops += 2 * pixels * layer.weight.numel()
            if isinstance(layer, ResidualBlock):
                flops += 2 * pixels * sum(op.weight.numel() for op in layer.residual
                                          if isinstance(op, nn.Conv2d))
            if isinstance(layer, nn.PixelShuffle):
                pixels *= layer.upscale_factor ** 2
    return flops
