"""Experimental sparse-constant factorized forward; not paper AT-v1/v2.

The active factors remain explicit. Zero coefficients are omitted at compile
time; forward uses the same row-factorized arithmetic and analytic backward as
the first candidate. No admission or acceleration is implied.
"""
import torch
from torch import nn
import triton
import triton.language as tl

from .at_rebuild_reference import SingleRowAlphaTensorReference


@triton.jit
def _sparse_row(A, B, OUT, STRIDE_K: tl.constexpr, STRIDE_N: tl.constexpr,
                K_BLOCKS: tl.constexpr, N: tl.constexpr, RANK: tl.constexpr,
                U: tl.constexpr, V: tl.constexpr, W: tl.constexpr,
                BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr):
    kb = tl.arange(0, BLOCK_K)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    cb = cols // 4
    oi = cols % 4
    km = kb < K_BLOCKS
    nm = cols < N
    acc = tl.full((BLOCK_K, BLOCK_N), 0.0, tl.float32)
    for r in tl.static_range(RANK):
        ea = tl.full((BLOCK_K,), 0.0, tl.float32)
        eb = tl.full((BLOCK_K, BLOCK_N), 0.0, tl.float32)
        for i in tl.static_range(4):
            uc = ((U >> (2 * (i * RANK + r))) & 3) - 1
            if uc != 0:
                a = tl.load(A + 4 * kb + i, mask=km, other=0.0)
                ea += a * uc
            for j in tl.static_range(4):
                vc = ((V >> (2 * ((4 * i + j) * RANK + r))) & 3) - 1
                if vc != 0:
                    b = tl.load(B + (4 * kb[:, None] + i) * STRIDE_K
                                + (4 * cb[None, :] + j) * STRIDE_N,
                                mask=km[:, None] & nm[None, :], other=0.0)
                    eb += b * vc
        wc = tl.full((BLOCK_N,), 0.0, tl.float32)
        for j in tl.static_range(4):
            wc_value = ((W >> (2 * (j * RANK + r))) & 3) - 1
            if wc_value != 0:
                wc = tl.where(oi == j, wc_value, wc)
        acc += ea[:, None] * eb * wc[None, :]
    tl.store(OUT + cols, tl.sum(acc, axis=0), mask=nm)


class _SparseForward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right, u, v, w, rank):
        if (not left.is_cuda or right.device != left.device or left.dtype != torch.float32
                or right.dtype != torch.float32 or left.ndim != 2 or right.ndim != 2
                or left.shape[0] != 1 or left.shape[1] != right.shape[0]
                or right.shape[0] % 4 or right.shape[1] % 4 or not left.is_contiguous()
                or right.shape[0] // 4 > 64):
            raise ValueError('Expected CUDA float32 [1,K] @ [K,N], K<=256, divisible by 4')
        k, n = right.shape
        out = torch.empty((1, n), dtype=left.dtype, device=left.device)
        _sparse_row[(triton.cdiv(n, 32),)](left, right, out, right.stride(0), right.stride(1),
            k // 4, n, rank, u, v, w, BLOCK_K=64, BLOCK_N=32, num_warps=4)
        ctx.save_for_backward(left, right)
        return out

    @staticmethod
    def backward(ctx, gradient):
        left, right = ctx.saved_tensors
        return (gradient @ right.t() if ctx.needs_input_grad[0] else None,
                left.t() @ gradient if ctx.needs_input_grad[1] else None,
                None, None, None, None)


class SparseConstantAlphaTensor(nn.Module):
    def __init__(self, factor_file):
        super().__init__()
        ref = SingleRowAlphaTensorReference(factor_file)
        self.active_rank = ref.active_rank
        def pack(z):
            values = z.reshape(-1).tolist()
            if any(x not in (-1, 0, 1) for x in values):
                raise ValueError('Sparse implementation requires coefficients in {-1,0,1}')
            return sum((int(x) + 1) << (2 * i) for i, x in enumerate(values))
        self.u, self.v, self.w = (pack(z) for z in (ref.u, ref.v, ref.w))

    def forward(self, left, right):
        return _SparseForward.apply(left, right, self.u, self.v, self.w, self.active_rank)
