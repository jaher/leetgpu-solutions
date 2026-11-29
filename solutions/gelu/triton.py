# GELU (LeetGPU #124) — Triton on the GB10 (sm_121).
# Exact erf-based formulation: y = 0.5*x*(1 + erf(x/sqrt(2))).
# (The tanh approximation is 1e-3 off — fails the 1e-5 tolerance.)
import torch
import triton
import triton.language as tl


@triton.jit
def _gelu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = 0.5 * x * (1.0 + tl.erf(x * 0.7071067811865476))
    tl.store(y_ptr + offs, y, mask=mask)


def solve(x: torch.Tensor, y: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _gelu_kernel[grid](x, y, n, BLOCK=BLOCK)
