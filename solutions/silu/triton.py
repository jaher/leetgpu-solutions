# SiLU (LeetGPU #52) — Triton on the GB10 (sm_121).
# out = x * sigmoid(x) = x / (1 + exp(-x)). For x >= ~88, sigmoid saturates
# to 1.0 (out = x); for x <= ~-104, exp overflows to inf and sigmoid = 0
# (out = 0) — tl.sigmoid handles both via IEEE semantics, but computing
# sigmoid from exp(-x) needs the inf path checked: exp(inf) → sigmoid = 1/(1+inf) = 0.
import torch
import triton
import triton.language as tl


@triton.jit
def _silu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = x * tl.sigmoid(x)
    tl.store(y_ptr + offs, y, mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _silu_kernel[grid](inp, out, n, BLOCK=BLOCK)
