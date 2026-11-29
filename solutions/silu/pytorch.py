# SiLU (LeetGPU #52) — pure PyTorch (no custom CUDA) on the GB10.
# out = x * sigmoid(x). F.silu has no out= kwarg in torch 2.14 (same as
# relu); compose from out=-capable ops: torch.sigmoid(inp, out=) then mul.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    torch.sigmoid(inp, out=out)
    out.mul_(inp)
