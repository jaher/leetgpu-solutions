# Batched matrix multiplication (LeetGPU #30) — pure PyTorch on the GB10.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          batch: int, m: int, n: int, k: int):
    c.copy_(torch.bmm(a, b))
