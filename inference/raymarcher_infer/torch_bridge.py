"""PyTorch autograd bridge: the C++ loss as a differentiable torch function of theta (4,), float64."""

from __future__ import annotations

import numpy as np
import torch

from .core import Problem


class _Loss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta: torch.Tensor, problem: Problem):
        L, g, _ = problem.loss(theta.detach().cpu().numpy().astype(np.float64), grad=True)
        ctx.save_for_backward(torch.as_tensor(g, dtype=theta.dtype, device=theta.device))
        return theta.new_tensor(L)

    @staticmethod
    def backward(ctx, grad_out):
        (g,) = ctx.saved_tensors
        return grad_out * g, None


def nll(theta: torch.Tensor, problem: Problem) -> torch.Tensor:
    """Negative log likelihood of problem at theta = (a, i, theta_g, PA), differentiable in theta (+inf outside range)."""
    if theta.shape != (4,):
        raise ValueError("theta must have shape (4,)")
    return _Loss.apply(theta, problem)
