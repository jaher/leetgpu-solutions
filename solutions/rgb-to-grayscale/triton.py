# RGB to grayscale (LeetGPU #66) — Triton on the GB10 (sm_121).
# gray[p] = 0.299*R[p] + 0.587*G[p] + 0.114*B[p]; flat RGB input, one
# thread per pixel (strided loads at 3p, 3p+1, 3p+2).
import torch
import triton
import triton.language as tl


@triton.jit
def _gray_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    r = tl.load(x_ptr + 3 * offs, mask=mask)
    g = tl.load(x_ptr + 3 * offs + 1, mask=mask)
    b = tl.load(x_ptr + 3 * offs + 2, mask=mask)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    tl.store(y_ptr + offs, y, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, width: int, height: int):
    n = width * height
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _gray_kernel[grid](inp, out, n, BLOCK=BLOCK)
