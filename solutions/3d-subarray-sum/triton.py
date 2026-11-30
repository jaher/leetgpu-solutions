# 3D subarray sum (LeetGPU #49) — Triton on the GB10 (sm_121).
# sum over input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL], int32 exact;
# layout ((d*m)+r)*k+c. One program per window row (flattened depth x row):
# BLOCK_C lanes walk the column window, tl.sum into a per-row int32
# partial, host folds (the #48 scheme with 2-D grid flattened to 1-D).
import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum3b_kernel(x_ptr, part_ptr, m, k, sd, sr, sc, ec, nrows,
                     BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    d_off = pid // nrows
    r_off = pid % nrows
    d = d_off + sd
    r = r_off + sr
    acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
    for c0 in range(0, ec - sc + 1, BLOCK_C):
        cols = c0 + tl.arange(0, BLOCK_C)
        cmask = cols <= ec - sc
        addr = (d.to(tl.int64) * m + r) * k + sc + cols
        acc += tl.load(x_ptr + addr, mask=cmask, other=0)
    tl.store(part_ptr + pid, tl.sum(acc))


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int,
          s_dep: int, e_dep: int, s_row: int, e_row: int,
          s_col: int, e_col: int):
    ndepth = e_dep - s_dep + 1
    nrows = e_row - s_row + 1
    lines = ndepth * nrows
    BLOCK_C = 1024
    part = torch.empty(lines, device=inp.device, dtype=torch.int32)
    _rowsum3b_kernel[(lines,)](inp, part, m, k, s_dep, s_row, s_col,
                               e_col, nrows, BLOCK_C=BLOCK_C, num_warps=4)
    out.fill_(int(part.long().sum().item()))
