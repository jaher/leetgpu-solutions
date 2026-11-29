# Mean squared error (LeetGPU #27) — Triton on the GB10 (sm_121).
# Fused per-block (diff^2) sums into partials, one-block reduce, divide
# by N on host write. Same partials scheme as dot-product (no atomic_sum
# contention).
import torch
import triton
import triton.language as tl


@triton.jit
def _sqsum_kernel(p_ptr, t_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    t = tl.load(t_ptr + offs, mask=mask, other=0.0)
    d = p - t
    tl.store(part_ptr + pid, tl.sum(d * d))


@triton.jit
def _smallsum_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(s_ptr, tl.sum(v))


def solve(p: torch.Tensor, t: torch.Tensor, mse: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=p.device, dtype=torch.float32)
    _sqsum_kernel[grid](p, t, part, n, BLOCK=BLOCK)
    RB = 1024
    while RB < nb:
        RB *= 2
    _smallsum_kernel[(1,)](part, mse, nb, BLOCK=RB)
    mse /= n
