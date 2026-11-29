# Matrix transpose (LeetGPU #3) — pure PyTorch (no custom CUDA) on the GB10.
# output(cols, rows) = input.T, filled in place via copy_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, rows: int, cols: int):
    out.copy_(inp.transpose(0, 1))
