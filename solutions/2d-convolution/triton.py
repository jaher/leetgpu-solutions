# 2D convolution (LeetGPU #10) — Triton on the GB10 (sm_121).
# Valid cross-correlation, stride 1: out[r,c] = sum_{i,j} in[r+i,c+j]*k[i,j].
# One program per (BLOCK_R, BLOCK_C) output tile; each accumulates over the
# K_R x K_C kernel in BK-sized row chunks, loading (BLOCK_C, BK) input
# windows. Kernel dims are runtime args (up to 15x15 in the perf shape),
# so the i-loop runs over K_R with a masked j-reduction per row.
import torch
import triton
import triton.language as tl


@triton.jit
def _conv2d_kernel(x_ptr, k_ptr, o_ptr,
                   in_rows, in_cols, k_rows, k_cols,
                   out_rows, out_cols,
                   BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
                   BK: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    orow = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    ocol = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = orow < out_rows
    cmask = ocol < out_cols
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for i in range(0, k_rows):
        in_row = orow[:, None] + i
        krow_ptr = k_ptr + i * k_cols
        for j0 in range(0, k_cols, BK):
            rj = j0 + tl.arange(0, BK)
            kjmask = rj < k_cols
            # input window: in[in_row, ocol + rj] -> (BLOCK_R, BLOCK_C, BK)
            win = in_row[:, None, :] * in_cols + ocol[None, :, None] + rj[None, None, :]
            wmask = (rmask[:, None, None] & cmask[None, :, None]) & kjmask[None, None, :]
            w = tl.load(x_ptr + win, mask=wmask, other=0.0)
            kv = tl.load(krow_ptr + rj, mask=kjmask, other=0.0)
            acc += tl.sum(w * kv[None, :, :], axis=2)
    tl.store(o_ptr + orow[:, None] * out_cols + ocol[None, :],
             acc, mask=rmask[:, None] & cmask[None, :])


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_rows: int, input_cols: int, kernel_rows: int, kernel_cols: int):
    out_rows = input_rows - kernel_rows + 1
    out_cols = input_cols - kernel_cols + 1
    BLOCK_R, BLOCK_C = 32, 32
    BK = 16
    grid = ((out_rows + BLOCK_R - 1) // BLOCK_R,
            (out_cols + BLOCK_C - 1) // BLOCK_C)
    _conv2d_kernel[grid](inp, k, out, input_rows, input_cols,
                         kernel_rows, kernel_cols, out_rows, out_cols,
                         BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, BK=BK,
                         num_warps=4)
