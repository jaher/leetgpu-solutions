# Softmax (LeetGPU #5) — Triton on the GB10 (sm_121).
# Global 1-D softmax over N (up to 500k), four small kernels:
#   1. per-block max -> atomic_max into a scalar (max is contention-free
#      in practice; only the true max wins),
#   2. per-block exp(x - max) partial sums -> one store per block
#      (atomic_add on ONE address from 489 blocks measured 4x slower
#      than this partials-plus-small-reduce scheme),
#   3. one-block reduction of the partial sums,
#   4. normalize: exp(x - max) / sum.
# Masked lanes load other=-inf so exp(-inf)=0 keeps them out of the sum.
import torch
import triton
import triton.language as tl


@triton.jit
def _max_kernel(x_ptr, m_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    tl.atomic_max(m_ptr, tl.max(x))


@triton.jit
def _expsum_kernel(x_ptr, m_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    m = tl.load(m_ptr)
    tl.store(part_ptr + pid, tl.sum(tl.exp(x - m)))


@triton.jit
def _smallsum_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(s_ptr, tl.sum(v))


@triton.jit
def _norm_kernel(x_ptr, m_ptr, s_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr)
    s = tl.load(s_ptr)
    tl.store(o_ptr + offs, tl.exp(x - m) / s, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    m = torch.full((1,), float("-inf"), device=inp.device, dtype=torch.float32)
    s = torch.zeros(1, device=inp.device, dtype=torch.float32)
    part = torch.empty(nb, device=inp.device, dtype=torch.float32)
    _max_kernel[grid](inp, m, n, BLOCK=BLOCK)
    _expsum_kernel[grid](inp, m, part, n, BLOCK=BLOCK)
    _smallsum_kernel[(1,)](part, s, nb, BLOCK=1024)
    _norm_kernel[grid](inp, m, s, out, n, BLOCK=BLOCK)
