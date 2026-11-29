# Top-K selection (LeetGPU #29) — Triton on the GB10 (sm_121).
# k-rounds global argmax + single-index mask: each round finds (max,
# first-index) via two-kernel partials (value partials + index partials
# resolved host-side per round), writes the value to the output slot,
# then masks exactly ONE occurrence (by index). O(k) passes over N;
# correct with duplicates. At the 50M/100 perf shape this is 100 passes
# (~x the phase-1 one-pass heap) — recorded honestly; torch.topk is
# the perf path.
import torch
import triton
import triton.language as tl


@triton.jit
def _maxval_kernel(x_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    tl.store(part_ptr + pid, tl.max(v))


@triton.jit
def _smallmax_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=float("-inf"))
    tl.store(s_ptr, tl.max(v))


@triton.jit
def _firstidx_kernel(x_ptr, s_ptr, idx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=float("-inf"))
    s = tl.load(s_ptr)
    # first index in this block attaining the max (V sentinel otherwise)
    idx = tl.min(tl.where(v == s, offs, n))
    tl.store(idx_ptr + pid, idx)


@triton.jit
def _maskone_kernel(x_ptr, idx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    idx = tl.load(idx_ptr)
    tl.store(x_ptr + offs, tl.where(offs == idx, float("-inf"), v), mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, k: int):
    work = inp.clone()
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.float32)
    s = torch.empty(1, device=inp.device, dtype=torch.float32)
    idxp = torch.empty(nb, device=inp.device, dtype=torch.int32)
    gidx = torch.empty(1, device=inp.device, dtype=torch.int32)
    RB = 1024
    while RB < nb:
        RB *= 2
    for r in range(k):
        _maxval_kernel[grid](work, part, n, BLOCK=BLOCK)
        _smallmax_kernel[(1,)](part, s, nb, BLOCK=RB)
        _firstidx_kernel[grid](work, s, idxp, n, BLOCK=BLOCK)
        # host resolves the global first index among block-first-indices
        valid = idxp[idxp < n]
        gidx[0] = valid.min()
        out[r] = s[0]
        _maskone_kernel[grid](work, gidx, n, BLOCK=BLOCK)
