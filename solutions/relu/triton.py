# ReLU (LeetGPU #21) — Triton on the GB10 (sm_121).
# out = max(0, x) elementwise, BLOCK-wide masked-tail programs.
import torch
import triton
import triton.language as tl


@triton.jit
def _relu_kernel(a_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, tl.maximum(a, 0.0), mask=mask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _relu_kernel[grid](inp, out, n, BLOCK=BLOCK)
