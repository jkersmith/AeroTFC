"""Cold Region Encoder: Dilated Convolutions + Strided Downsampling.

Aggressive spatial compression for non-salient background regions.
Each stage: dilated convs (wide receptive field) -> strided conv (spatial reduction).

3 stages, H -> H/2 -> H/4 -> H/8, dilation rates [2, 4], ~80K parameters.
"""

import torch
import torch.nn as nn


class DilatedSepConv(nn.Module):
    """Depthwise separable dilated convolution."""

    def __init__(self, in_channels, out_channels, dilation=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, 3, padding=dilation,
            dilation=dilation, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.pointwise(self.depthwise(x))))


class DilatedColdStage(nn.Module):
    """One stage: [DilatedConv(d=2) -> DilatedConv(d=4)] -> StridedConv(s=2).

    Captures wide context with dilated convs, then downsamples with strided conv.
    """

    def __init__(self, in_channels, out_channels, use_double_dilation=True):
        super().__init__()
        mid_channels = in_channels if use_double_dilation else out_channels

        self.dilated1 = DilatedSepConv(in_channels, mid_channels, dilation=2)
        if use_double_dilation:
            self.dilated2 = DilatedSepConv(mid_channels, mid_channels, dilation=4)
        else:
            self.dilated2 = None

        self.downsample = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.dilated1(x)
        if self.dilated2 is not None:
            x = self.dilated2(x)
        return self.downsample(x)


class DilatedColdEncoder(nn.Module):
    """Dilated + Strided encoder for cold (non-salient) regions.

    Input:  [B, C_in, H, W]     (C_in=64, full resolution)
    Output: [B, C_out, H/8, W/8] (C_out=128, downsampled 8x)

    Progressive channel & receptive field growth:
        Stage 1: 64  -> 64,  H   -> H/2  (d=2,4)
        Stage 2: 64  -> 96,  H/2 -> H/4  (d=2,4)
        Stage 3: 96  -> 128, H/4 -> H/8  (d=2 only)
    """

    def __init__(self, in_channels: int = 64, out_channels: int = 128):
        super().__init__()

        self.stage1 = DilatedColdStage(
            in_channels, 64, use_double_dilation=True
        )  # H -> H/2

        self.stage2 = DilatedColdStage(
            64, 96, use_double_dilation=True
        )  # H/2 -> H/4

        self.stage3 = DilatedColdStage(
            96, out_channels, use_double_dilation=False
        )  # H/4 -> H/8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)  # H/2
        x = self.stage2(x)  # H/4
        x = self.stage3(x)  # H/8
        return x
