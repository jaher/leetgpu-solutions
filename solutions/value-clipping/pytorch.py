# Value clipping (LeetGPU #62) — pure PyTorch (no custom CUDA) on the GB10.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, lo: float, hi: float, n: int):
    torch.clamp(inp, min=lo, max=hi, out=out)
