# Gaussian blur (LeetGPU #28) — Triton on the GB10 (sm_121).
# conv2d with SAME padding (k//2), single channel, arbitrary kernel:
# out[r,c] = sum_{i,j} in[r+i-ph, c+j-pw]*k[i,j], zero outside.
# Same structure as the 2d-convolution winner with the shifted window;
# boundary rows/cols are masked per-load (other=0.0).
import torch
import triton
import triton.language as tl


@triton.jit
def _blur_kernel(x_ptr, k_ptr, o_ptr, h, w, kh, kw,
                 BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr,
                 BK: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    orow = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    ocol = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = orow < h
    cmask = ocol < w
    omask = rmask[:, None] & cmask[None, :]
    ph = kh // 2
    pw = kw // 2
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    for i in range(0, kh):
        in_row = orow + i - ph
        row_ok = (in_row >= 0) & (in_row < h)
        krow_base = i * kw
        for j0 in range(0, kw, BK):
            rj = j0 + tl.arange(0, BK)
            jmask = rj < kw
            in_col = ocol[:, None] + rj[None, :] - pw
            col_ok = (in_col >= 0) & (in_col < w)
            win = in_row[:, None, None] * w + in_col[None, :, :]
            wmask = row_ok[:, None, None] & col_ok[None, :, :] \
                & jmask[None, None, :]
            wv = tl.load(x_ptr + win, mask=wmask, other=0.0)
            kv = tl.load(k_ptr + krow_base + rj, mask=jmask, other=0.0)
            acc += tl.sum(wv * kv[None, None, :], axis=2)
    tl.store(o_ptr + orow[:, None] * w + ocol[None, :], acc, mask=omask)


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_rows: int, input_cols: int, kernel_rows: int, kernel_cols: int):
    BLOCK_R, BLOCK_C = 32, 32
    BK = 16
    grid = ((input_rows + BLOCK_R - 1) // BLOCK_R,
            (input_cols + BLOCK_C - 1) // BLOCK_C)
    _blur_kernel[grid](inp, k, out, input_rows, input_cols,
                       kernel_rows, kernel_cols,
                       BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C, BK=BK, num_warps=4)
