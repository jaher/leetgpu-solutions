# 2D subarray sum (LeetGPU #48) — pure PyTorch (no custom CUDA) on the GB10.
# The input arrives flat (n*m); reshape, slice the window, sum in int64.
# Output via fill_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int,
          s_row: int, e_row: int, s_col: int, e_col: int):
    x = inp.view(n, m)
    out.fill_(int(x[s_row:e_row + 1, s_col:e_col + 1].long().sum().item()))
