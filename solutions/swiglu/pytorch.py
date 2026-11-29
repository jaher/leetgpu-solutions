# SwiGLU (LeetGPU #54) — pure PyTorch (no custom CUDA) on the GB10.
# out = silu(x1) * x2 where x1, x2 = input.chunk(2). Composed from
# out-capable ops: sigmoid(out=) computes silu's sigmoid in place, then
# mul_ twice (by x1 and x2).
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    half = n // 2
    x1 = inp[:half]
    x2 = inp[half:]
    torch.sigmoid(x1, out=out)
    out.mul_(x1).mul_(x2)
