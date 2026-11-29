# Prefix sum (LeetGPU #16) — pure PyTorch (no custom CUDA) on the GB10.
# torch.cumsum is a native scan kernel; copy into the out buffer.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    out.copy_(torch.cumsum(inp, dim=0))
