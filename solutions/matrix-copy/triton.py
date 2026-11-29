# Matrix copy (LeetGPU #31) — Triton on the GB10 (sm_121).
# Flat 1D copy: the (N,N) matrix is contiguous, so a BLOCK-wide masked-tail
# elementwise kernel over N*N elements is exactly a memcpy.
import torch
import triton
import triton.language as tl


@triton.jit
def _copy_kernel(a_ptr, b_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    a = tl.load(a_ptr + offs, mask=mask)
    tl.store(b_ptr + offs, a, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, n: int):
    BLOCK = 1024
    total = n * n
    grid = ((total + BLOCK - 1) // BLOCK,)
    _copy_kernel[grid](a, b, total, BLOCK=BLOCK)
