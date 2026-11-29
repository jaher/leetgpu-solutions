# Sigmoid (LeetGPU #68) — pure PyTorch (no custom CUDA) on the GB10.
# torch.sigmoid HAS out= (unlike relu/silu).
import torch


def solve(x: torch.Tensor, y: torch.Tensor, n: int):
    torch.sigmoid(x, out=y)
