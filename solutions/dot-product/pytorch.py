# Dot product (LeetGPU #17) — pure PyTorch (no custom CUDA) on the GB10.
# torch.dot is a fused cuBLAS dot; write via the item into the 1-element out.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, result: torch.Tensor, n: int):
    result[0] = torch.dot(a, b)
