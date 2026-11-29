# 2D max pooling (LeetGPU #42) — Triton on the GB10 (sm_121).
# NCHW max_pool2d with kernel_size/stride/padding: out dims
# (H+2p-k)//s + 1; OOB window positions are skipped (other=-inf keeps
# them out of the max). One program per (BLOCK_H, BLOCK_W) output tile
# per (n, c); the k x k window is a runtime loop with a
# (BLOCK_H, BLOCK_W, k) masked gather — max of floats is exact.
import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool_kernel(x_ptr, o_ptr, n, c, h, w, k, s, p,
                    ho, wo,
                    BH: tl.constexpr, BW: tl.constexpr):
    pc = tl.program_id(0)   # flattened n*c channel id
    ph = tl.program_id(1)
    pw = tl.program_id(2)
    orow = ph * BH + tl.arange(0, BH)
    ocol = pw * BW + tl.arange(0, BW)
    hmask = orow < ho
    wmask = ocol < wo
    omask = hmask[:, None] & wmask[None, :]
    base = pc * h * w
    obase = pc * ho * wo
    acc = tl.full((BH, BW), float("-inf"), dtype=tl.float32)
    for ki in range(0, k):
        hh = orow * s - p + ki
        hok = (hh >= 0) & (hh < h)
        for kj in range(0, k):
            ww = ocol * s - p + kj
            wok = (ww >= 0) & (ww < w)
            m = hok[:, None] & wok[None, :]
            v = tl.load(x_ptr + base + hh[:, None] * w + ww[None, :],
                        mask=m, other=float("-inf"))
            acc = tl.maximum(acc, v)
    tl.store(o_ptr + obase + orow[:, None] * wo + ocol[None, :], acc,
             mask=omask)


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, c: int, h: int, w: int,
          kernel_size: int, stride: int, padding: int):
    ho = (h + 2 * padding - kernel_size) // stride + 1
    wo = (w + 2 * padding - kernel_size) // stride + 1
    BH, BW = 32, 32
    grid = (n * c, (ho + BH - 1) // BH, (wo + BW - 1) // BW)
    _maxpool_kernel[grid](inp, out, n, c, h, w, kernel_size, stride,
                          padding, ho, wo, BH=BH, BW=BW, num_warps=4)
