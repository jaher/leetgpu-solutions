# Matrix addition (LeetGPU #8) — Triton on the GB10 (sm_121).
# Flat 1D masked-tail elementwise (contiguous matrices — same as matrix-copy).
import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(a_ptr, b_ptr, c_ptr, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, n: int):
    BLOCK = 1024
    total = n * n
    grid = ((total + BLOCK - 1) // BLOCK,)
    _add_kernel[grid](a, b, c, total, BLOCK=BLOCK)
