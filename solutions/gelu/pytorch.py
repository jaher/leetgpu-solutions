# GELU (LeetGPU #124) — pure PyTorch (no custom CUDA) on the GB10.
# Exact formulation (approximate="none" — erf-based, NOT the tanh approx).
import torch
import torch.nn.functional as F


def solve(x: torch.Tensor, y: torch.Tensor, n: int):
    y.copy_(F.gelu(x, approximate="none"))
