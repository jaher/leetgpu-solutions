# Value clipping (LeetGPU #62) — Triton on the GB10 (sm_121).
# out = min(max(x, lo), hi), scalar lo/hi broadcast.
import torch
import triton
import triton.language as tl


@triton.jit
def _clamp_kernel(x_ptr, y_ptr, lo, hi, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.minimum(tl.maximum(x, lo), hi)
    tl.store(y_ptr + offs, y, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, lo: float, hi: float, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _clamp_kernel[grid](inp, out, lo, hi, n, BLOCK=BLOCK)
