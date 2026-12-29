"""Mamba-Inspired Lightweight SSM Bottleneck.

From "CNN-LocalMamba Architectures for Learned Image Compression" (2025).

Replaces the linear-attention Transformer with a selective State Space Model
(SSM). Key advantages:
- O(N) complexity (vs Transformer O(N·d²))
- Selective: input-dependent parameters focus on important tokens
- Gated: output gate controls information flow
- Fewer parameters, faster inference

The architecture:
    x → LayerNorm → SSM(selective scan) → Gate → residual → LayerNorm → MLP → residual
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """Simplified selective State Space Model (Mamba-like).

    Core recurrence:
        h_t = a_t * h_{t-1} + b_t * x_t     (state update)
        y_t = c_t * h_t + d_t * x_t           (output)

    All parameters (a, b, c, d) are input-dependent, computed from x
    via linear projections. This selectivity is the key Mamba innovation.

    Complexity: O(N·d) — linear in sequence length.
    """

    def __init__(self, dim: int, d_state: int = 16, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.d_state = d_state

        # Input projections for SSM parameters
        # b, c: [B,N,d_state];  delta, gate: [B,N,dim]
        self.x_proj = nn.Linear(dim, d_state + d_state + dim * 2, bias=False)

        # Learnable "A" parameter (state transition, discretized)
        # A controls how much of the past state is retained
        self.A_log = nn.Parameter(torch.randn(dim, d_state) * 0.01)

        # Output projection
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, C] input sequence
        Returns:
            [B, N, C] output
        """
        B, N, C = x.shape

        # Project input to get SSM parameters
        proj = self.x_proj(x)  # [B, N, d_state*2 + dim*2]
        b_raw, c_raw, delta, gate = torch.split(
            proj, [self.d_state, self.d_state, C, C], dim=-1
        )

        # Compute selective parameters
        b = F.softplus(b_raw)                     # [B, N, d_state]  (positive)
        c = c_raw                                  # [B, N, d_state]
        delta = F.softplus(delta)                  # [B, N, C]  (positive, timescale)
        gate = torch.sigmoid(gate)                 # [B, N, C]  (output gate, 0-1)

        # Discretize A: A_bar = exp(-delta * exp(A_log))
        # Negative sign ensures stability (A_bar < 1 → h decays)
        A = -torch.exp(self.A_log)                 # [C, d_state]
        A_bar = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))
        # A_bar: [B, N, C, d_state]

        # Prepare for scan: h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        # B_bar_t = delta_t * b_t  (Euler discretization)
        B_bar = delta.unsqueeze(-1) * b.unsqueeze(-2)  # [B, N, C, d_state]

        # Parallel scan (vectorized) — avoids per-token Python loop
        # h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        # Solution: h_t = sum_{k=0..t} (prod_{j=k+1..t} A_bar_j) * B_bar_k * x_k
        x_in = x.unsqueeze(-1)  # [B, N, C, 1]
        Bx = B_bar * x_in       # [B, N, C, d_state]

        # Cumprod of A_bar along the time dimension
        A_cumprod = torch.cumprod(A_bar, dim=1)  # [B, N, C, d_state]

        # Divide by the product term to get "from k to t" products
        # prod_{j=k+1..t} A_bar_j = A_cumprod[:,t] / A_cumprod[:,k]
        # Use cumulative sum of (Bx / A_cumprod), then multiply by A_cumprod
        Bx_div = Bx / (A_cumprod + 1e-8)
        h_scan = torch.cumsum(Bx_div, dim=1) * A_cumprod  # [B, N, C, d_state]

        # y_t = c_t · h_t  (c: [B,N,d_state] -> [B,N,1,d_state] broadcasts with [B,N,C,d_state])
        y = (c.unsqueeze(-2) * h_scan).sum(dim=-1)  # [B, N, C]

        # Apply gate and project
        y = y * gate
        return self.dropout(self.out_proj(y))


class MambaBlock(nn.Module):
    """Mamba block: LayerNorm → SSM → residual → LayerNorm → MLP → residual.

    Replaces TransformerBlock with linear complexity.
    """

    def __init__(self, dim: int = 192, d_state: int = 16, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.ssm = SelectiveSSM(dim, d_state, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.ssm(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class MambaBottleneck(nn.Module):
    """Mamba-based lightweight bottleneck for latent feature refinement.

    Replaces LightweightTransformer with O(N) complexity SSM.
    Fewer parameters (~500K vs ~1.7M for transformer) and faster inference.

    Input:  [B, C, H, W]  (e.g., [B, 192, 32, 32])
    Output: [B, C, H, W]  (same shape)
    """

    def __init__(self, dim: int = 192, depth: int = 2,
                 d_state: int = 16, dropout: float = 0.0,
                 max_spatial_size: int = 64):
        super().__init__()
        self.dim = dim

        # Input projection
        self.proj_in = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        # 2D position embedding
        self.pos_embed = nn.Parameter(
            torch.randn(1, dim, max_spatial_size, max_spatial_size) * 0.02
        )

        # Mamba blocks
        self.blocks = nn.ModuleList([
            MambaBlock(dim, d_state, dropout) for _ in range(depth)
        ])

        self.norm_out = nn.LayerNorm(dim)

        # Output projection
        self.proj_out = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.proj_in(x)

        # Spatial → sequence
        x_seq = x.flatten(2).transpose(1, 2)  # [B, H*W, C]

        # Add position embedding
        if H != self.pos_embed.shape[2] or W != self.pos_embed.shape[3]:
            pos = F.interpolate(self.pos_embed, size=(H, W),
                                mode='bilinear', align_corners=False)
        else:
            pos = self.pos_embed
        pos_seq = pos.flatten(2).transpose(1, 2)
        x_seq = x_seq + pos_seq

        # Mamba blocks (O(N) complexity)
        for block in self.blocks:
            x_seq = block(x_seq)

        x_seq = self.norm_out(x_seq)

        # Sequence → spatial
        x = x_seq.transpose(1, 2).reshape(B, C, H, W)
        return self.proj_out(x)
