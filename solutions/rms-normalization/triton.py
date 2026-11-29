# RMS normalization (LeetGPU #50) — Triton on the GB10 (sm_121).
# Global 1-D RMSNorm: two kernels (partials sum-of-squares + one-block
# reduce, then the normalize pass with gamma/beta scalars).
import torch
import triton
import triton.language as tl


@triton.jit
def _sqsum_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(part_ptr + pid, tl.sum(x * x))


@triton.jit
def _smallsum_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(s_ptr, tl.sum(v))


@triton.jit
def _norm_kernel(x_ptr, s_ptr, o_ptr, n, gamma, beta, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.load(s_ptr)
    rms = tl.sqrt(s / n + eps)
    tl.store(o_ptr + offs, gamma * x / rms + beta, mask=mask)


def solve(inp: torch.Tensor, gamma: float, beta: float,
          out: torch.Tensor, n: int, eps: float):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.float32)
    s = torch.zeros(1, device=inp.device, dtype=torch.float32)
    _sqsum_kernel[grid](inp, part, n, BLOCK=BLOCK)
    RB = 1024
    while RB < nb:
        RB *= 2
    _smallsum_kernel[(1,)](part, s, nb, BLOCK=RB)
    _norm_kernel[grid](inp, s, out, n, gamma, beta, eps, BLOCK=BLOCK)
