"""Autograd-capable, single-row AlphaTensor factorization reference.

This deliberately materializes intermediate tensors; it is NOT a fused kernel,
not a deployment backend, and is not the historical AT-v1 or AT-v2.
Factors must first pass the exact integer tensor check in the CPU screen.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn


class SingleRowAlphaTensorReference(nn.Module):
    """Execute a real 4x4 factorization on [1,K] @ [K,N], K,N divisible by 4."""

    def __init__(self, factor_file: str | Path):
        super().__init__()
        with np.load(factor_file, allow_pickle=False) as data:
            u, v, w = (np.asarray(data[name], dtype=np.float64) for name in ('U', 'V', 'W'))
        if u.shape != v.shape or u.shape != w.shape or u.ndim != 2 or u.shape[0] != 16:
            raise ValueError('Expected U, V, W with identical [16, rank] shapes')
        target = np.zeros((16, 16, 16), dtype=np.float64)
        for i in range(4):
            for j in range(4):
                for k in range(4):
                    target[4*i+k, 4*k+j, 4*i+j] = 1.0
        actual = np.einsum('ir,jr,kr->ijk', u, v, w, optimize=True)
        if not np.array_equal(actual, target):
            raise ValueError('Factors do not exactly reconstruct the row-major real matmul tensor')
        active = np.any(u[:4] != 0, axis=0) & np.any(v != 0, axis=0) & np.any(w[:4] != 0, axis=0)
        self.register_buffer('u', torch.from_numpy(u[:4, active].copy()))
        self.register_buffer('v', torch.from_numpy(v[:, active].copy()))
        self.register_buffer('w', torch.from_numpy(w[:4, active].copy()))
        self.original_rank = u.shape[1]
        self.active_rank = int(active.sum())

    def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        if (left.ndim != 2 or right.ndim != 2 or left.shape[0] != 1
                or left.shape[1] != right.shape[0] or right.shape[0] % 4 or right.shape[1] % 4):
            raise ValueError('Expected [1,K] @ [K,N] with K,N divisible by 4')
        if left.dtype != right.dtype or left.device != right.device or not left.is_floating_point():
            raise TypeError('Operands must share floating dtype and device')
        k, n = right.shape
        u, v, w = (x.to(device=left.device, dtype=left.dtype) for x in (self.u, self.v, self.w))
        left_blocks = left.reshape(k // 4, 4)
        right_blocks = right.reshape(k // 4, 4, n // 4, 4).permute(0, 2, 1, 3).reshape(k // 4, n // 4, 16)
        encoded_left = left_blocks @ u
        encoded_right = right_blocks @ v
        products = encoded_left[:, None, :] * encoded_right
        return (products @ w.t()).sum(dim=0).reshape(1, n)


class AnalyticBackwardAlphaTensor(torch.autograd.Function):
    """AT-F reference: factorized forward; exact-matmul analytic backward."""

    @staticmethod
    def forward(ctx, left, right, reference):
        ctx.save_for_backward(left, right)
        return reference(left, right)

    @staticmethod
    def backward(ctx, gradient):
        left, right = ctx.saved_tensors
        grad_left = gradient @ right.t() if ctx.needs_input_grad[0] else None
        grad_right = left.t() @ gradient if ctx.needs_input_grad[1] else None
        return grad_left, grad_right, None
