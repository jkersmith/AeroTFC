"""Lightweight Transformer Bottleneck with Linear Attention.

Uses linear attention (O(N·d²)) for efficient global context modeling
on latent features. Operates on pixel-level tokens at H_latent x W_latent
resolution WITHOUT further spatial downsampling.

Architecture: spatial -> token sequence -> 2x LinearAttention -> spatial.
~800K parameters at default config.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearAttention(nn.Module):
    """Linear attention: O(N·d²) complexity.

    phi(Q) = elu(Q) + 1
    phi(K) = elu(K) + 1
    KV = phi(K)^T @ V   [B, h, d, d]
    out = normalize(phi(Q) @ KV)
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, dim] -> [B, N, dim]"""
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, h, N, d]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Kernel: elu + 1 for positivity
        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0

        # Compact KV: O(d²) instead of O(N²)
        kv = torch.einsum('bhnk,bhne->bhke', k, v)      # [B, h, d, d]
        out = torch.einsum('bhnk,bhke->bhne', q, kv)    # [B, h, N, d]

        # Normalize
        z = k.sum(dim=-1, keepdim=True)                  # [B, h, N, 1]
        norm = torch.einsum('bhnk,bhne->bhne', q, z) + 1e-8
        out = out / norm

        # Merge heads
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """MLP with GELU, expansion ratio 2.0 (lightweight)."""

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        hidden_dim = dim * 2
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with linear attention."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = LinearAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class LightweightTransformer(nn.Module):
    """Lightweight transformer for latent feature refinement.

    Input:  [B, C, H_latent, W_latent]  (e.g., [B, 192, 32, 32])
    Output: [B, C, H_latent, W_latent]  (same spatial resolution)

    Uses pixel-level tokens (each spatial position = one token)
    with linear attention for O(N·d²) complexity.
    """

    def __init__(self, dim: int = 192, depth: int = 2,
                 num_heads: int = 4, dropout: float = 0.0,
                 max_spatial_size: int = 64):
        super().__init__()
        self.dim = dim
        self.max_spatial_size = max_spatial_size

        # Input projection: spatial conv (preserves resolution)
        self.proj_in = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        # Learnable 2D position embedding for up to max_spatial_size x max_spatial_size
        self.pos_embed = nn.Parameter(
            torch.randn(1, dim, max_spatial_size, max_spatial_size) * 0.02
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, num_heads, dropout)
            for _ in range(depth)
        ])

        self.norm_out = nn.LayerNorm(dim)

        # Output projection (preserves resolution)
        self.proj_out = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, H, W]
        Returns:
            [B, C, H, W] same spatial size
        """
        B, C, H, W = x.shape

        # Input project
        x = self.proj_in(x)

        # Spatial -> sequence: [B, C, H, W] -> [B, H*W, C]
        x_seq = x.flatten(2).transpose(1, 2)  # [B, H*W, C]

        # Add 2D position embedding (interpolate if needed)
        if H != self.pos_embed.shape[2] or W != self.pos_embed.shape[3]:
            pos = F.interpolate(
                self.pos_embed, size=(H, W),
                mode='bilinear', align_corners=False
            )
        else:
            pos = self.pos_embed
        pos_seq = pos.flatten(2).transpose(1, 2)  # [1, H*W, C]
        x_seq = x_seq + pos_seq

        # Transformer blocks
        for block in self.blocks:
            x_seq = block(x_seq)

        x_seq = self.norm_out(x_seq)

        # Sequence -> spatial: [B, H*W, C] -> [B, C, H, W]
        x = x_seq.transpose(1, 2).reshape(B, C, H, W)

        # Output projection
        return self.proj_out(x)
