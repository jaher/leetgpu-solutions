# Causal Depthwise Conv1d (LeetGPU #90) — Triton on the GB10 (sm_121).
# One program per (batch, l-block): each program handles ALL D channels
# for a block of L positions — the K-tap dot runs over the channel
# axis in chunks (channels-last layout makes x[b, l, d] loads
# coalesced along d). src = l + k - (K-1), masked src >= 0. Harness
# convention (kernel order per the CUDA reference).
import torch
import triton
import triton.language as tl


@triton.jit
def _dwconv_kernel(x_ptr, w_ptr, b_ptr, o_ptr, L, D, K,
                   BL: tl.constexpr, BD: tl.constexpr):
    b = tl.program_id(0)
    pl = tl.program_id(1)
    rl = pl * BL + tl.arange(0, BL)
    lmask = rl < L
    rd = tl.arange(0, BD)
    acc = tl.zeros((BL, BD), dtype=tl.float32)
    for k in range(0, K):
        src = rl + (k - (K - 1))
        smask = src >= 0
        for d0 in range(0, D, BD):
            rd2 = d0 + rd
            dm = rd2 < D
            wv = tl.load(w_ptr + rd2 * K + k, mask=dm, other=0.0)
            xv = tl.load(x_ptr + (b * L + src)[:, None] * D + rd2[None, :],
                         mask=(smask & lmask)[:, None] & dm[None, :],
                         other=0.0)
            acc += wv[None, :] * xv
    for d0 in range(0, D, BD):
        rd2 = d0 + rd
        dm = rd2 < D
        bv = tl.load(b_ptr + rd2, mask=dm, other=0.0)
        tl.store(o_ptr + (b * L + rl)[:, None] * D + rd2[None, :],
                 acc + bv[None, :], mask=lmask[:, None] & dm[None, :])


def solve(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          output: torch.Tensor, B: int, L: int, D: int, K: int):
    BL, BD = 32, 256
    grid = (B, (L + BL - 1) // BL)
    _dwconv_kernel[grid](x, weight, bias, output, L, D, K, BL=BL, BD=BD,
                         num_warps=4)
