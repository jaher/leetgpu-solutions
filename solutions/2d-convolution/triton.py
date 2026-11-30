# 2D convolution (LeetGPU #10) — Triton on the GB10 (sm_121).
# Valid cross-correlation, stride 1: out[r,c] = sum_{i,j} in[r+i,c+j]*k[i,j].
# One program per (8, 32) output tile; per kernel row i the full KMAX-wide
# kernel row loads once and the (BLOCK_R, BLOCK_C, KMAX) input window folds
# with tl.sum(axis=2) — a single chunk per row (no BK splitting; KMAX =
# next_pow2(k_cols) covers the whole row). Block sweep on the perf shape
# (3072x3072, 15x15): (32,32,w4) 2.99 ms -> (8,32,w2) 2.20 ms; the fold
# order lands ~6e-6 from the no-TF32 cuDNN reference (1e-4 tol).
import torch, triton, triton.language as tl

@triton.jit
def _k5(x_ptr, k_ptr, o_ptr, in_cols, k_cols, k_rows,
        out_rows, out_cols, KMAX: tl.constexpr,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    orow = pr * BLOCK_R + tl.arange(0, BLOCK_R)
    ocol = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    rmask = orow < out_rows
    cmask = ocol < out_cols
    acc = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)
    kk = tl.arange(0, KMAX)
    kmask1d = kk < k_cols
    for i in range(0, k_rows):
        kvec = tl.load(k_ptr + i * k_cols + kk, mask=kmask1d, other=0.0)
        # window (BLOCK_R, BLOCK_C, KMAX)
        win = (orow[:, None, None] + i) * in_cols + \
              ocol[None, :, None] + kk[None, None, :]
        wmask = (rmask[:, None, None] & cmask[None, :, None]) & kmask1d[None, None, :]
        w = tl.load(x_ptr + win, mask=wmask, other=0.0)
        acc += tl.sum(w * kvec[None, None, :], axis=2)
    tl.store(o_ptr + orow[:, None] * out_cols + ocol[None, :],
             acc, mask=rmask[:, None] & cmask[None, :])

def solve(inp, k, out, ir, ic, kr, kc):
    OR, OC = ir - kr + 1, ic - kc + 1
    KMAX = triton.next_power_of_2(kc)
    grid = ((OR + 7) // 8, (OC + 31) // 32)
    _k5[grid](inp, k, out, ic, kc, kr, OR, OC,
              KMAX=KMAX, BLOCK_R=8, BLOCK_C=32, num_warps=2)
