# Interleave arrays (LeetGPU #63) — Triton on the GB10 (sm_121).
# out[2i] = A[i]; out[2i+1] = B[i]. One thread per output PAIR: two
# adjacent stores per thread (both lanes of the pair), coalesced reads.
import torch
import triton
import triton.language as tl


@triton.jit
def _interleave_kernel(a_ptr, b_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(o_ptr + 2 * offs, a, mask=mask)
    tl.store(o_ptr + 2 * offs + 1, b, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _interleave_kernel[grid](a, b, out, n, BLOCK=BLOCK)
