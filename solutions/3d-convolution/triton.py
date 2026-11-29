# 3D convolution (LeetGPU #11) — Triton on the GB10 (sm_121).
# Valid 3-D cross-correlation, stride 1, depth-major layout:
# out[z,y,x] = sum_{dz,dy,dx} in[z+dz,y+dy,x+dx]*k[dz,dy,dx].
# One program per (BLOCK_D, BLOCK_R, BLOCK_C) output tile; accumulates
# over the runtime kernel dims in (kd, kr, BK) chunks — the innermost
# window axis is a broadcast-MAC reduce (no tl.dot, no tf32 concerns).
import torch
import triton
import triton.language as tl


@triton.jit
def _conv3d_kernel(x_ptr, k_ptr, o_ptr,
                   in_d, in_r, in_c, kd, kr, kc,
                   out_d, out_r, out_c,
                   BLOCK_D: tl.constexpr, BLOCK_R: tl.constexpr,
                   BLOCK_C: tl.constexpr, BK: tl.constexpr):
    pz = tl.program_id(0)
    py = tl.program_id(1)
    px = tl.program_id(2)
    oz = pz * BLOCK_D + tl.arange(0, BLOCK_D)
    orow = py * BLOCK_R + tl.arange(0, BLOCK_R)
    ocol = px * BLOCK_C + tl.arange(0, BLOCK_C)
    zmask = oz < out_d
    rmask = orow < out_r
    cmask = ocol < out_c
    mr = (zmask[:, None, None] & rmask[None, :, None]) & cmask[None, None, :]
    acc = tl.zeros((BLOCK_D, BLOCK_R, BLOCK_C), dtype=tl.float32)
    for dz in range(0, kd):
        for dy in range(0, kr):
            # window rows: in[(oz+dz), (orow+dy), (ocol + dx)] -> (BD, BR, BK)
            row_base = (oz + dz)[:, None, None] * (in_r * in_c) \
                + (orow + dy)[None, :, None] * in_c + ocol[None, None, :]
            krow_base = dz * (kr * kc) + dy * kc
            for dx0 in range(0, kc, BK):
                rd = dx0 + tl.arange(0, BK)
                kdmask = rd < kc
                win = row_base[:, :, :, None] + rd[None, None, None, :]
                wmask = mr[:, :, :, None] & kdmask[None, None, None, :]
                w = tl.load(x_ptr + win, mask=wmask, other=0.0)
                kv = tl.load(k_ptr + krow_base + rd, mask=kdmask, other=0.0)
                acc += tl.sum(w * kv[None, None, None, :], axis=3)
    tl.store(o_ptr + (oz[:, None, None] * (out_r * out_c)
                      + orow[None, :, None] * out_c + ocol[None, None, :]),
             acc, mask=mr)


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_depth: int, input_rows: int, input_cols: int,
          kernel_depth: int, kernel_rows: int, kernel_cols: int):
    out_d = input_depth - kernel_depth + 1
    out_r = input_rows - kernel_rows + 1
    out_c = input_cols - kernel_cols + 1
    BLOCK_D, BLOCK_R, BLOCK_C = 4, 16, 32
    BK = 16
    grid = ((out_d + BLOCK_D - 1) // BLOCK_D,
            (out_r + BLOCK_R - 1) // BLOCK_R,
            (out_c + BLOCK_C - 1) // BLOCK_C)
    _conv3d_kernel[grid](inp, k, out, input_depth, input_rows, input_cols,
                         kernel_depth, kernel_rows, kernel_cols,
                         out_d, out_r, out_c,
                         BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
                         BK=BK, num_warps=4)
