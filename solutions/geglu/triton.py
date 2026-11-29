# GeGLU (LeetGPU #65) — Triton on the GB10 (sm_121).
# out[i] = x1[i] * gelu(x2[i]); x1 = input[:N/2], x2 = input[N/2:].
# NOTE the gating side: the SECOND half gets the gelu (opposite of SwiGLU).
import torch
import triton
import triton.language as tl


@triton.jit
def _geglu_kernel(x_ptr, y_ptr, half, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < half
    x1 = tl.load(x_ptr + offs, mask=mask)
    x2 = tl.load(x_ptr + offs + half, mask=mask)
    gelu = 0.5 * x2 * (1.0 + tl.erf(x2 * 0.7071067811865476))
    tl.store(y_ptr + offs, x1 * gelu, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    half = n // 2
    BLOCK = 1024
    grid = ((half + BLOCK - 1) // BLOCK,)
    _geglu_kernel[grid](inp, out, half, BLOCK=BLOCK)
