# Subarray sum (LeetGPU #47) — Triton on the GB10 (sm_121).
# output[0] = sum input[S..E] inclusive, int32 exact. Per-block masked
# sums over the [S, E] window into an int32 partials vector, host fold
# (the count-2d #44 scheme; the window has ~98M elements at perf shape).
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, part_ptr, s, e, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = s + pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs <= e
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    tl.store(part_ptr + pid, tl.sum(x))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, s: int, e: int):
    length = e - s + 1
    BLOCK = 1024
    grid = ((length + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.int32)
    _partial_kernel[grid](inp, part, s, e, BLOCK=BLOCK)
    out.fill_(int(part.sum().item()))
