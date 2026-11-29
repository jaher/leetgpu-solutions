# SwiGLU (LeetGPU #54) — Triton on the GB10 (sm_121).
# out[i] = silu(x1[i]) * x2[i] where x1 = input[:N/2], x2 = input[N/2:].
# One thread per output element; two loads, one sigmoid, two multiplies.
import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu_kernel(x_ptr, y_ptr, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half
    x1 = tl.load(x_ptr + offs, mask=mask)
    x2 = tl.load(x_ptr + offs + half, mask=mask)
    y = x1 * tl.sigmoid(x1) * x2
    tl.store(y_ptr + offs, y, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    half = n // 2
    BLOCK = 1024
    grid = ((half + BLOCK - 1) // BLOCK,)
    _swiglu_kernel[grid](inp, out, half, BLOCK=BLOCK)
