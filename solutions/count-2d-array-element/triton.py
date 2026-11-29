# Count 2D array element (LeetGPU #44) — Triton on the GB10 (sm_121).
# count of input[i] == K over N x M int32. Two-level partials: per-block
# masked sums into a partials vector, host fp fold (the monte-carlo #35
# scheme — nb can exceed one block's capacity).
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, part_ptr, n, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    tl.store(part_ptr + pid, tl.sum((x == K).to(tl.int32)))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int):
    total = n * m
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.int32)
    _partial_kernel[grid](inp, part, total, k, BLOCK=BLOCK)
    out.fill_(int(part.sum().item()))
