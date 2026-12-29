"""Content-Adaptive Encoder with saliency-guided dual-branch architecture.

Hot branch: Full-resolution DenseBlock (dense connections for detail preservation)
Cold branch: Dilated + Strided convolutions (wide receptive field, 8x downsampling)
Fusion: Saliency-weighted element-wise blend at H/8 latent resolution.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dense_hot_encoder import DenseHotEncoder
from .dilated_cold_encoder import DilatedColdEncoder


class AdaptiveEncoder(nn.Module):
    """Dual-path encoder with saliency-weighted feature fusion.

    Input:  image [B, 3, H, W], saliency S [B, 1, H/8, W/8]
    Output: latent y [B, M_latent, H/8, W/8]

    Pipeline:
        1. Shared stem: 3x3 conv (keeps full resolution)
        2. Hot path: DenseBlock at full HxW -> progressive strided down to H/8
        3. Cold path: DilatedStrided, direct H -> H/8
        4. Fusion: S * hot_down + (1-S) * cold at H/8
        5. Refine: final 3x3 conv
    """

    def __init__(self, in_channels: int = 3, stem_channels: int = 64,
                 hot_out: int = 128, cold_out: int = 128,
                 M_latent: int = 192, growth_rate: int = 16,
                 dense_layers: int = 4, latent_stride: int = 8):
        super().__init__()
        if latent_stride not in (8, 16):
            raise ValueError("latent_stride must be 8 or 16")
        self.latent_stride = latent_stride

        # Shared stem: full-resolution initial feature extraction
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stem_channels, 3, stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.ReLU(inplace=True),
        )

        # Hot branch: full-res DenseBlock
        self.hot_encoder = DenseHotEncoder(
            in_channels=stem_channels,
            out_channels=hot_out,
            growth_rate=growth_rate,
            num_layers=dense_layers,
        )

        # Cold branch: dilated + strided 8x down
        self.cold_encoder = DilatedColdEncoder(
            in_channels=stem_channels,
            out_channels=cold_out,
        )

        # Progressive hot downsampling: H -> H/2 -> H/4 -> H/8
        self.hot_down1 = nn.Sequential(
            nn.Conv2d(hot_out, hot_out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hot_out),
            nn.ReLU(inplace=True),
        )
        self.hot_down2 = nn.Sequential(
            nn.Conv2d(hot_out, hot_out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hot_out),
            nn.ReLU(inplace=True),
        )
        self.hot_down3 = nn.Sequential(
            nn.Conv2d(hot_out, hot_out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hot_out),
            nn.ReLU(inplace=True),
        )

        # Fusion refinement
        assert hot_out == cold_out, \
            f"hot_out ({hot_out}) must equal cold_out ({cold_out}) for fusion"
        self.fuse_channels = hot_out

        self.refine = nn.Sequential(
            nn.Conv2d(self.fuse_channels, M_latent, 3, padding=1, bias=False),
            nn.BatchNorm2d(M_latent),
            nn.ReLU(inplace=True),
        )
        self.latent_down = (
            nn.Sequential(
                nn.Conv2d(
                    M_latent, M_latent, 3, stride=2, padding=1, bias=False
                ),
                nn.BatchNorm2d(M_latent),
                nn.ReLU(inplace=True),
            )
            if latent_stride == 16
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor,
                saliency: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:        [B, 3, H, W] input image
            saliency: [B, 1, H/8, W/8] saliency map in [0, 1]
        Returns:
            latent y: [B, M_latent, H/8, W/8]
        """
        # Shared stem
        feats = self.stem(x)  # [B, 64, H, W]

        # Hot path: full-res DenseBlock -> progressive downsampling
        hot_feats = self.hot_encoder(feats)     # [B, 128, H, W]
        hot_feats = self.hot_down1(hot_feats)    # [B, 128, H/2, W/2]
        hot_feats = self.hot_down2(hot_feats)    # [B, 128, H/4, W/4]
        hot_feats = self.hot_down3(hot_feats)    # [B, 128, H/8, W/8]

        # Cold path: dilated + strided
        cold_feats = self.cold_encoder(feats)    # [B, 128, H/8, W/8]

        # Saliency-weighted fusion at H/8
        # Upsample saliency if needed (should already be H/8)
        if saliency.shape[-2:] != hot_feats.shape[-2:]:
            saliency = F.interpolate(
                saliency, size=hot_feats.shape[-2:],
                mode='bilinear', align_corners=False
            )

        fused = saliency * hot_feats + (1.0 - saliency) * cold_feats  # [B, 128, H/8, W/8]

        # Refine
        return self.latent_down(self.refine(fused))
