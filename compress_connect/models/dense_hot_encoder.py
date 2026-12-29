"""Hot Region Encoder: Full-resolution DenseBlock with dense connections.

Operates at FULL resolution (no downsampling) to preserve maximum detail
for regions of interest identified by the saliency map.

Uses depthwise separable convolutions throughout for parameter efficiency.
Growth rate k=16, 4 dense layers, ~25K parameters.
"""

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable: DWConv3x3 + PWConv1x1 + BN + ReLU."""

    def __init__(self, in_channels, out_channels, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 3, padding=1,
            groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))


class DenseLayer(nn.Module):
    """Single dense layer: BN-ReLU-DepthwiseSepConv with growth_rate output."""

    def __init__(self, in_channels: int, growth_rate: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = DepthwiseSeparableConv(in_channels, growth_rate)

    def forward(self, x):
        out = self.conv(self.relu(self.bn(x)))
        return torch.cat([x, out], dim=1)


class TransitionLayer(nn.Module):
    """Transition layer: BN-ReLU-1x1Conv to compress channel dimension."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return self.conv(self.relu(self.bn(x)))


class DenseHotEncoder(nn.Module):
    """Full-resolution DenseBlock for hot region feature extraction.

    Input:  [B, C_in, H, W]    (C_in=64, full resolution)
    Output: [B, C_out, H, W]   (C_out=128, full resolution)

    Architecture:
        Layer 1: 64+16=80 channels
        Layer 2: 80+16=96 channels
        Layer 3: 96+16=112 channels
        Layer 4: 112+16=128 channels
        Transition: 128 -> 128 (1x1 conv compression)
    """

    def __init__(self, in_channels: int = 64, out_channels: int = 128,
                 growth_rate: int = 16, num_layers: int = 4):
        super().__init__()

        self.layers = nn.ModuleList()
        current_channels = in_channels

        for _ in range(num_layers):
            self.layers.append(DenseLayer(current_channels, growth_rate))
            current_channels += growth_rate

        self.transition = TransitionLayer(current_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full-resolution forward pass, no spatial reduction."""
        for layer in self.layers:
            x = layer(x)  # concat growth each time
        return self.transition(x)
