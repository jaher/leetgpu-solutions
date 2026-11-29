# FP16 dot product (LeetGPU #58) — Triton on the GB10 (sm_121).
# Per-block fp16 mul with fp32 tl.sum partials, one-block reduce, fp16
# store. The 100M perf shape: 800 MB of fp16 in, L2-resident partially.
import torch
import triton
import triton.language as tl


@triton.jit
def _mulsum_kernel(a_ptr, b_ptr, part_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(part_ptr + pid, tl.sum(a * b))


@triton.jit
def _smallsum_kernel(part_ptr, s_ptr, nb, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < nb
    v = tl.load(part_ptr + offs, mask=mask, other=0.0)
    tl.store(s_ptr, tl.sum(v))


def solve(a: torch.Tensor, b: torch.Tensor, result: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=a.device, dtype=torch.float32)
    _mulsum_kernel[grid](a, b, part, n, BLOCK=BLOCK)
    RB = 1024
    while RB < nb:
        RB *= 2
    _smallsum_kernel[(1,)](part, result, nb, BLOCK=RB)
