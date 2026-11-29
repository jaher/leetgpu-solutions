# Count array element (LeetGPU #43) — Triton on the GB10 (sm_121).
# Two-kernel partials (dot-product template): per-block equality count,
# one-block reduce into the int32 output.
import torch
import triton
import triton.language as tl


@triton.jit
def _count_kernel(x_ptr, part_ptr, n, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    c = tl.sum((x == K).to(tl.int32))
    tl.store(part_ptr + pid, c)


@triton.jit
def _smallsum_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0)
    tl.store(s_ptr, tl.sum(v))


def solve(inp: torch.Tensor, output: torch.Tensor, n: int, k: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.int32)
    _count_kernel[grid](inp, part, n, k, BLOCK=BLOCK)
    RB = 1024
    while RB < nb:
        RB *= 2
    _smallsum_kernel[(1,)](part, output, nb, BLOCK=RB)
