"""Adaptive Decoder with PixelShuffle upsampling.

Symmetric reconstruction from the fused latent representation.
Uses PixelShuffle (sub-pixel convolution) to avoid checkerboard artifacts
common with transposed convolutions.

Input:  [B, M_latent, H/8, W/8]  (fused latent from entropy model)
Output: [B, 3, H, W]              (reconstructed image)

Note: The decoder does NOT need the saliency map -- the fusion already
happened in the encoder. Decoder simply reconstructs from the fused latent.
"""

import torch
import torch.nn as nn


class PixelShuffleUpsample(nn.Module):
    """2x upsampling via sub-pixel convolution. No checkerboard artifacts."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * 4, 3, padding=1, bias=False)
        self.shuffle = nn.PixelShuffle(2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.shuffle(self.conv(x))))


class AdaptiveDecoder(nn.Module):
    """Decoder that reconstructs image from fused latent representation.

    Input:  [B, M_latent, H/8, W/8]
    Output: [B, 3, H, W]

    Architecture:
        Initial projection (M_latent -> 128)
        3x PixelShuffleUpsample blocks (128->64, 64->32, 32->16)
        Each block: 2x upsample + conv refinement
        Reconstruction head: 16 -> 3
    """

    def __init__(
        self,
        M_latent: int = 192,
        init_channels: int = 128,
        latent_stride: int = 8,
    ):
        super().__init__()
        if latent_stride not in (8, 16):
            raise ValueError("latent_stride must be 8 or 16")
        self.latent_stride = latent_stride

        # Initial projection from latent space
        self.proj_in = nn.Sequential(
            nn.Conv2d(M_latent, init_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
        )

        # Upsampling blocks: each does 2x upsampling
        self.up1 = self._make_upsample_block(init_channels, 64)   # H/8 -> H/4
        self.up2 = self._make_upsample_block(64, 32)              # H/4 -> H/2
        self.up3 = self._make_upsample_block(32, 16)              # H/2 -> H
        self.up4 = (
            self._make_upsample_block(16, 16)
            if latent_stride == 16
            else nn.Identity()
        )

        # Reconstruction head
        self.head = nn.Conv2d(16, 3, 3, padding=1)

    @staticmethod
    def _make_upsample_block(in_ch, out_ch):
        """PixelShuffle up + two conv refinement layers."""
        return nn.Sequential(
            PixelShuffleUpsample(in_ch, out_ch),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y_hat: [B, M_latent, H/8, W/8] quantized latent
        Returns:
            x_hat: [B, 3, H, W] reconstructed image
        """
        x = self.proj_in(y_hat)
        x = self.up1(x)  # H/4
        x = self.up2(x)  # H/2
        x = self.up3(x)  # H
        x = self.up4(x)
        return self.head(x)
