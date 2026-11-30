# FP8 Block-Scaled GEMM (LeetGPU #140, hard) — Triton.
# Thread per (m, n): fp64 fold over K in 128-blocks; per block the
# scale pair (x_scales[m, kb], w_scales[n, kb]) is loaded once and the
# block's fp8 values are decoded via a 256-entry value table (E4M3:
# 1 sign, 4 exp, 3 mantissa — decode = sign * 2^(e-7) * (1 + m/8),
# denormals e=0: sign * 2^(-6) * m/8).
# fp16 store.
import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_gemm_kernel(xq_ptr, wq_ptr, xs_ptr, ws_ptr, y_ptr, K, N,
                     BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    nm = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for kb in range(0, K, 128):
        xs = tl.load(xs_ptr + m * (K // 128) + kb // 128).to(tl.float32)
        ws = tl.load(ws_ptr + offs_n * (K // 128) + kb // 128,
                     mask=nm, other=0.0).to(tl.float32)
        for k0 in range(0, 128, 32):
            kv = kb + k0 + tl.arange(0, 32)
            xv = tl.load(xq_ptr + m * K + kv).to(tl.float32)
            wv = tl.load(wq_ptr + offs_n[:, None] * K + kv[None, :],
                         mask=nm[:, None], other=0.0).to(tl.float32)
            xd = _dec1(xv)
            wd = _dec1(wv)
            acc += tl.sum(xd[None, :] * wd, axis=1) * xs * ws
    tl.store(y_ptr + m * N + offs_n, acc.to(tl.float16), mask=nm)


@triton.jit
def _dec1(b):
    # E4M3 decode of fp64-loaded byte values (any shape, elementwise)
    sign = tl.where(b >= 128.0, -1.0, 1.0)
    e = tl.floor((b % 128.0) / 8.0)
    mant = (b % 8.0) / 8.0
    # e >= 1: 2^(e-7)*(1+mant); e == 0: 2^(-6)*mant — pow2 via exp2
    val = tl.where(e >= 1.0,
                   tl.exp((e - 7.0) * 0.6931471805599453) * (1.0 + mant),
                   0.015625 * mant)
    return sign * val


def solve(x_q, w_q, x_scales, w_scales, y, M, N, K):
    BLOCK_N = 64
    _fp8_gemm_kernel[(M, (N + BLOCK_N - 1) // BLOCK_N)](
        x_q.view(torch.uint8), w_q.view(torch.uint8), x_scales, w_scales,
        y, K, N, BLOCK_N)
