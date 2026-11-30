# 2D subarray sum (LeetGPU #48) — Triton on the GB10 (sm_121).
# sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact. One program per
# window row: BLOCK_C lanes sum the row's column window into a per-row
# partial (coalesced within the row), host folds the row partials in
# int64. Rows up to 10000 -> 10000 partials, host fold is trivial.
import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum_kernel(x_ptr, part_ptr, m, sr, er, sc, ec, BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    row = pid + sr
    acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for c0 in range(0, ec - sc + 1, BLOCK_C):
        cols = c0 + tl.arange(0, BLOCK_C)
        cmask = cols <= ec - sc
        acc += tl.load(x_ptr + row.to(tl.int64) * m + sc + cols,
                       mask=cmask, other=0)
    tl.store(part_ptr + pid, tl.sum(acc))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int,
          s_row: int, e_row: int, s_col: int, e_col: int):
    nrows = e_row - s_row + 1
    BLOCK_C = 2048
    grid = (nrows,)
    part = torch.empty(nrows, device=inp.device, dtype=torch.int32)
    _rowsum_kernel[grid](inp, part, m, s_row, e_row, s_col, e_col,
                         BLOCK_C=BLOCK_C, num_warps=8)
    out.fill_(int(part.long().sum().item()))
