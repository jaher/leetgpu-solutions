# 2D subarray sum (LeetGPU #48) — pure PyTorch (no custom CUDA) on the GB10.
# The input arrives flat (n*m); reshape, slice the window, sum. int32
# accumulation is 4x faster than int64 on the GB10 (2.15 vs 9.15 ms at the
# 10000x10000 perf shape) and exact for the spec's value ranges (the perf
# case sums to ~6.6e8, inside int32); the harness check compares against an
# int64 reference, and the CUDA path also accumulates int32 — same class.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int,
          s_row: int, e_row: int, s_col: int, e_col: int):
    x = inp.view(n, m)
    out.fill_(int(x[s_row:e_row + 1, s_col:e_col + 1].sum(dtype=torch.int32).item()))