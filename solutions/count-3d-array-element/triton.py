# Count 3D array element (LeetGPU #45) — Triton on the GB10 (sm_121).
# count of input == P over N x M x K int32 (flat). Same two-level scheme
# as #44: per-block masked sums, host fold.
import torch
import triton
import triton.language as tl


@triton.jit
def _partial_kernel(x_ptr, part_ptr, total, P, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    x = tl.load(x_ptr + offs, mask=mask, other=0)
    tl.store(part_ptr + pid, tl.sum((x == P).to(tl.int32)))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int, p: int):
    total = n * m * k
    BLOCK = 1024
    grid = ((total + BLOCK - 1) // BLOCK,)
    nb = grid[0]
    part = torch.empty(nb, device=inp.device, dtype=torch.int32)
    _partial_kernel[grid](inp, part, total, p, BLOCK=BLOCK)
    out.fill_(int(part.sum().item()))
