# Sigmoid (LeetGPU #68) — Triton on the GB10 (sm_121).
# y = 1/(1+exp(-x)); the ±1000 test magnitudes exercise exp overflow:
# x=-1000 gives exp(inf) → 1/inf = 0 (correct), x=1000 gives exp(-inf)=0
# → 1.0 (correct). IEEE semantics handle both tails.
import torch
import triton
import triton.language as tl


@triton.jit
def _sigmoid_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = 1.0 / (1.0 + tl.exp(-x))
    tl.store(y_ptr + offs, y, mask=mask)


def solve(x: torch.Tensor, y: torch.Tensor, n: int):
    BLOCK = 1024
    grid = ((n + BLOCK - 1) // BLOCK,)
    _sigmoid_kernel[grid](x, y, n, BLOCK=BLOCK)
