# Subarray sum (LeetGPU #47) — pure PyTorch (no custom CUDA) on the GB10.
# x[S:E+1].sum() in int64 headroom (values fit int32 by construction, but
# the .long() cast costs nothing and is exact regardless); output via fill_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, s: int, e: int):
    out.fill_(int(inp[s:e + 1].long().sum().item()))
