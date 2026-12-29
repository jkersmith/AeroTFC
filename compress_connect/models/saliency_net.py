"""Saliency Detection Network for hot/cold region classification.

Dual purpose:
1. Output saliency map at H/8 for adaptive encoder fusion
2. Shared feature extractor at H/16 for similarity grouping

Architecture: lightweight depthwise-separable convolutions, ~35K parameters.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalization(channels, norm_type):
    if norm_type == "group":
        return nn.GroupNorm(max(1, math.gcd(int(channels), 8)), channels)
    return nn.BatchNorm2d(channels)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution: DWConv + PWConv + BN + ReLU.

    Much more parameter-efficient than regular Conv2d:
        Regular: in_c * out_c * k^2
        DepthSep: in_c * k^2 + in_c * out_c
    """

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding=1, dilation=1, bias=False,
                 norm_type="batch"):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            stride=stride, padding=padding, dilation=dilation,
            groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=bias)
        self.bn = _normalization(out_channels, norm_type)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


class SaliencyNet(nn.Module):
    """Lightweight saliency detection network (~35K parameters).

    Input:  [B, 3, H, W]
    Output: [B, 1, H/8, W/8] saliency map, values in [0, 1]

    The shared feature extractor output at H/16 is exposed via
    extract_features() for use in the similarity grouping module.
    """

    def __init__(
        self,
        base_channels: int = 32,
        norm_type: str = "batch",
        head_type: str = "single",
    ):
        super().__init__()
        self.head_type = str(head_type).lower()
        if self.head_type not in {"single", "dual"}:
            raise ValueError("head_type must be 'single' or 'dual'")

        # -- Shared feature extractor (H -> H/16) --
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, stride=2, padding=1, bias=False),
            _normalization(base_channels, norm_type),
            nn.ReLU(inplace=True),
        )  # H/2

        self.stage1 = DepthwiseSeparableConv(
            base_channels, base_channels * 2, stride=2, norm_type=norm_type
        )  # H/4

        self.stage2 = DepthwiseSeparableConv(
            base_channels * 2, base_channels * 2, stride=2, norm_type=norm_type
        )  # H/8

        self.stage3 = DepthwiseSeparableConv(
            base_channels * 2, base_channels * 2, stride=2, norm_type=norm_type
        )  # H/16

        # -- Saliency head (H/16 -> H/8) --
        self.saliency_conv1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1, bias=False),
            _normalization(base_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.saliency_conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, 3, padding=1, bias=False),
            _normalization(base_channels // 2, norm_type),
            nn.ReLU(inplace=True),
        )
        self.saliency_out = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(base_channels // 2, 1, 1),
            nn.Sigmoid(),
        )
        if self.head_type == "dual":
            self.presence_conv = nn.Sequential(
                nn.Conv2d(
                    base_channels // 2,
                    base_channels // 2,
                    3,
                    padding=1,
                    bias=False,
                ),
                _normalization(base_channels // 2, norm_type),
                nn.ReLU(inplace=True),
            )
            self.presence_out = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(base_channels // 2, 1, 1),
                nn.Sigmoid(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full forward: image -> saliency map [B, 1, H/8, W/8]."""
        return self.forward_components(x)["saliency"]

    def forward_components(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return compatible saliency plus explicit object-presence components."""
        features = self._extract_shared_features(x)
        body = self._saliency_body(features)
        importance = self.saliency_out(body)
        if self.head_type == "single":
            return {
                "saliency": importance,
                "importance": importance,
                "presence": torch.ones_like(importance),
            }
        presence = self.presence_out(self.presence_conv(body))
        return {
            "saliency": presence * importance,
            "importance": importance,
            "presence": presence,
        }

    def _extract_shared_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract shared features at H/16. Also used by grouping module."""
        x = self.stem(x)      # H/2
        x = self.stage1(x)    # H/4
        x = self.stage2(x)    # H/8
        x = self.stage3(x)    # H/16
        return x

    def _saliency_body(self, features: torch.Tensor) -> torch.Tensor:
        """Transform H/16 shared features before the output heads."""
        x = self.saliency_conv1(features)
        return self.saliency_conv2(x)

    def _saliency_head(self, features: torch.Tensor) -> torch.Tensor:
        """Legacy helper retained for callers that need the fused map."""
        body = self._saliency_body(features)
        importance = self.saliency_out(body)
        if self.head_type == "single":
            return importance
        return self.presence_out(self.presence_conv(body)) * importance

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature vectors for similarity grouping.

        Returns [B, 64] normalized feature vectors from H/16 spatial features.
        """
        features = self._extract_shared_features(x)  # [B, 64, H/16, W/16]
        features = F.adaptive_avg_pool2d(features, 1)  # [B, 64, 1, 1]
        features = features.view(features.size(0), -1)  # [B, 64]
        return F.normalize(features, p=2, dim=1)
