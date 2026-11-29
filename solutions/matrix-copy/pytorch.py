# Matrix copy (LeetGPU #31) — pure PyTorch (no custom CUDA) on the GB10.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, n: int):
    b.copy_(a)
