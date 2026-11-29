# GeGLU (LeetGPU #65) — pure PyTorch (no custom CUDA) on the GB10.
# out = x1 * gelu(x2), x1 = input[:N/2], x2 = input[N/2:].
# NOTE the gating side: the SECOND half gets the gelu (opposite of SwiGLU).
# Composed from out-capable ops: erf(x2/sqrt2) -> out, transform to gelu
# in place, mul_(x1).
import math
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    half = n // 2
    x1 = inp[:half]
    x2 = inp[half:]
    torch.erf(x2 / math.sqrt(2.0), out=out)
    out.mul_(0.5).mul_(x2).add_(x2 * 0.5).mul_(x1)
