# 3D subarray sum (LeetGPU #49) — pure PyTorch (no custom CUDA) on the GB10.
# The input arrives flat; reshape to (n, m, k) (layout ((d*m)+r)*k+c),
# slice the 3-D window, sum in int64. Output via fill_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int,
          s_dep: int, e_dep: int, s_row: int, e_row: int,
          s_col: int, e_col: int):
    v = inp.view(n, m, k)
    out.fill_(int(v[s_dep:e_dep + 1, s_row:e_row + 1,
                     s_col:e_col + 1].long().sum().item()))
