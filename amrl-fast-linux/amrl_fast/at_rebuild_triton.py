"""Experimental fused single-row AlphaTensor candidate for CUDA SM75+.

This code is an uncalibrated candidate, not AT-v1/v2 and not automatically
admitted. It explicitly computes factor encodings, rank products and decoding.
Training uses standard analytic matmul backward (AT-F). Unsupported shapes or
devices raise instead of silently falling back.
"""
import torch
from torch import nn
import triton
import triton.language as tl

from .at_rebuild_reference import SingleRowAlphaTensorReference


@triton.jit
def _single_row_factorized(A, B, U, V, W, OUT, STRIDE_K: tl.constexpr,
                           STRIDE_N: tl.constexpr, K_BLOCKS: tl.constexpr,
                           N: tl.constexpr, RANK: tl.constexpr,
                           BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    kb = tl.arange(0, BLOCK_K)
    columns = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    column_block = columns // 4
    output_index = columns % 4
    k_mask = kb < K_BLOCKS
    n_mask = columns < N
    accumulator = tl.full((BLOCK_K, BLOCK_N), 0.0, tl.float32)
    for r in range(RANK):
        encoded_a = tl.full((BLOCK_K,), 0.0, tl.float32)
        encoded_b = tl.full((BLOCK_K, BLOCK_N), 0.0, tl.float32)
        for i in tl.static_range(4):
            a = tl.load(A + 4 * kb + i, mask=k_mask, other=0.0)
            u = tl.load(U + i * RANK + r)
            encoded_a += a * u
            for j in tl.static_range(4):
                weight = tl.load(B + (4 * kb[:, None] + i) * STRIDE_K
                                 + (4 * column_block[None, :] + j) * STRIDE_N,
                                 mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                coefficient = tl.load(V + (4 * i + j) * RANK + r)
                encoded_b += weight * coefficient
        out_coefficient = tl.load(W + output_index * RANK + r, mask=n_mask, other=0.0)
        accumulator += encoded_a[:, None] * encoded_b * out_coefficient[None, :]
    result = tl.sum(accumulator, axis=0)
    tl.store(OUT + columns, result, mask=n_mask)


class _FactorizedForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, u, v, w):
        if (not left.is_cuda or not right.is_cuda or left.dtype != torch.float32
                or right.dtype != torch.float32 or left.ndim != 2 or right.ndim != 2
                or left.shape[0] != 1 or left.shape[1] != right.shape[0]
                or right.shape[0] % 4 or right.shape[1] % 4):
            raise ValueError('Expected CUDA float32 [1,K] @ [K,N] with K,N divisible by 4')
        if not left.is_contiguous() or any(x.device != left.device or x.dtype != left.dtype
                                           or not x.is_contiguous() for x in (u, v, w)):
            raise ValueError('Input and factor buffers must be contiguous and colocated')
        if right.device != left.device:
            raise ValueError('Operands must share a device')
        k, n = right.shape
        if k // 4 > 64:
            raise ValueError('This initial candidate supports K <= 256')
        rank = u.shape[1]
        output = torch.empty((1, n), dtype=left.dtype, device=left.device)
        _single_row_factorized[(triton.cdiv(n, 32),)](
            left, right, u, v, w, output, right.stride(0), right.stride(1),
            k // 4, n, rank, BLOCK_K=64, BLOCK_N=32, num_warps=4)
        ctx.save_for_backward(left, right)
        return output

    @staticmethod
    def backward(ctx, gradient):
        left, right = ctx.saved_tensors
        grad_left = gradient @ right.t() if ctx.needs_input_grad[0] else None
        grad_right = left.t() @ gradient if ctx.needs_input_grad[1] else None
        return grad_left, grad_right, None, None, None


class TritonSingleRowAlphaTensor(nn.Module):
    """Real factorized forward with standard analytical backward; not calibrated."""

    def __init__(self, factor_file):
        super().__init__()
        ref = SingleRowAlphaTensorReference(factor_file)
        self.register_buffer('u', ref.u.float().contiguous())
        self.register_buffer('v', ref.v.float().contiguous())
        self.register_buffer('w', ref.w.float().contiguous())
        self.active_rank = ref.active_rank

    def forward(self, left, right):
        return _FactorizedForward.apply(left, right, self.u, self.v, self.w)
