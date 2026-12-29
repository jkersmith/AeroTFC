"""Differentiable bounds and non-negative model parameterizations."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class _LowerBoundFunction(torch.autograd.Function):
    """Lower bound that preserves gradients moving values into range."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        values: torch.Tensor,
        bound: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(values, bound)
        return torch.maximum(values, bound)

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        values, bound = ctx.saved_tensors
        pass_through = (values >= bound) | (grad_output < 0)
        return pass_through.to(grad_output.dtype) * grad_output, None


def lower_bound(values: torch.Tensor, bound: float) -> torch.Tensor:
    """Apply a lower bound without trapping parameters below the boundary."""
    return _LowerBoundFunction.apply(
        values, values.new_tensor(float(bound))
    )


class NonnegativeParameterizer:
    """Square reparameterization with a trainable near-zero region."""

    def __init__(
        self,
        minimum: float = 0.0,
        reparam_offset: float = 2 ** -18,
    ) -> None:
        if minimum < 0.0:
            raise ValueError("minimum must be non-negative")
        if reparam_offset <= 0.0:
            raise ValueError("reparam_offset must be positive")
        self.minimum = float(minimum)
        self.pedestal = float(reparam_offset) ** 2
        self.bound = math.sqrt(self.minimum + self.pedestal)

    def init(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.clamp_min(values + self.pedestal, self.pedestal))

    def __call__(self, parameters: torch.Tensor) -> torch.Tensor:
        bounded = lower_bound(parameters, self.bound)
        return bounded.square() - self.pedestal


class LowerBound(nn.Module):
    """Module wrapper whose bound is intentionally absent from state dicts."""

    def __init__(self, bound: float) -> None:
        super().__init__()
        self.bound = float(bound)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return lower_bound(values, self.bound)
