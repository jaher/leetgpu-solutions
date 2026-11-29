# Count array element (LeetGPU #43) — pure PyTorch on the GB10.
import torch


def solve(inp: torch.Tensor, output: torch.Tensor, n: int, k: int):
    output[0] = (inp == k).sum()
