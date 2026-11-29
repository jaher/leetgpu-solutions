# Vector addition (LeetGPU #1) — Triton on the GB10 (sm_121).
# Layout contract (matches the CUDA solve): C = A + B elementwise, N up to
# 100M; the phase-2 harness passes device tensors plus N and expects C filled.
import torch
import triton
import triton.language as tl


@triton.jit
def _add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    tl.store(c_ptr + offs, a + b, mask=mask)


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _add_kernel[grid](a, b, c, n, BLOCK=BLOCK)
