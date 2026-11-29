# ReLU (LeetGPU #21) — pure PyTorch (no custom CUDA) on the GB10.
# torch.relu has no out= kwarg in torch 2.14; clamp(min=0) writes into the
# caller's buffer directly and is the same max(0, x) computation.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    torch.clamp(inp, min=0.0, out=out)
