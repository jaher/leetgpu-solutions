# Matrix addition (LeetGPU #8) — pure PyTorch (no custom CUDA) on the GB10.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, n: int):
    torch.add(a, b, out=c)
