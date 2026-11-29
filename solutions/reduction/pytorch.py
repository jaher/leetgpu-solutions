# Reduction (LeetGPU #4) — pure PyTorch (no custom CUDA) on the GB10.
# torch.sum uses fp32 accumulation by default; upcast to double for the
# reference's numerics, then write the single float back.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    out[0] = torch.sum(inp.double()).float()
