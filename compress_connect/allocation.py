"""Shared task-resource ranking operations."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def contextual_priority_score(
    score: torch.Tensor,
    context_cells: int = 1,
    context_weight: float = 0.25,
) -> torch.Tensor:
    """Blend neighboring evidence into scores before a fixed-budget Top-k.

    This operation changes ranking only.  It never expands a selected binary
    mask, so the caller's final resource budget remains unchanged.
    """
    cells = max(0, int(context_cells))
    weight = float(context_weight)
    if not 0.0 <= weight <= 1.0:
        raise ValueError("context_weight must be in [0, 1]")
    score = score.float().clamp(0.0, 1.0)
    if cells == 0 or weight == 0.0:
        return score
    kernel = 2 * cells + 1
    local_max = F.max_pool2d(score, kernel, stride=1, padding=cells)
    local_mean = F.avg_pool2d(
        score,
        kernel,
        stride=1,
        padding=cells,
        count_include_pad=False,
    )
    context = 0.5 * (local_max + local_mean)
    return ((1.0 - weight) * score + weight * context).clamp(0.0, 1.0)
