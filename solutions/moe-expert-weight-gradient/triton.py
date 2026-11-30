# MoE Expert Weight Gradient (LeetGPU #155, medium) — Triton.
# One program per (g, (k, n)-tile of 64): dW[g] = X[s:e]^T @ dY[s:e]
# with the ragged reduction dim; zero-fill for empty groups. The
# (k, n) tile loops the group's rows in chunks of 32, fp64 accumulate.
# Wrapper zero-fills dW first (every element written).
import torch
import triton
import triton.language as tl


@triton.jit
def _dw_kernel(x_ptr, dy_ptr, offs_ptr, dw_ptr, K, N,
               BT: tl.constexpr, BN: tl.constexpr):
    g = tl.program_id(0)
    k0 = tl.program_id(1) * BT
    n0 = tl.program_id(2) * BN
    s = tl.load(offs_ptr + g)
    e = tl.load(offs_ptr + g + 1)
    offs_k = k0 + tl.arange(0, BT)
    offs_n = n0 + tl.arange(0, BN)
    mk = offs_k < K
    mn = offs_n < N
    acc = tl.zeros((BT, BN), dtype=tl.float64)
    for m0 in range(0, e - s, 32):
        mv = m0 + tl.arange(0, 32)
        mm = (mv < e - s) & (e > s)
        xv = tl.load(x_ptr + (s + mv)[:, None] * K + offs_k[None, :],
                     mask=mm[:, None] & mk[None, :], other=0.0).to(tl.float64)
        yv = tl.load(dy_ptr + (s + mv)[:, None] * N + offs_n[None, :],
                     mask=mm[:, None] & mn[None, :], other=0.0).to(tl.float64)
        acc += tl.dot(tl.trans(xv), yv)
    tl.store(dw_ptr + (g * K + offs_k[:, None]) * N + offs_n[None, :],
             acc.to(tl.float32), mask=mk[:, None] & mn[None, :])


def solve(X, dY, group_offsets, dW, G, M_total, K, N):
    dW.zero_()
    _dw_kernel[(G, (K + 63) // 64, (N + 63) // 64)](X, dY, group_offsets,
                                                    dW, K, N, 64, 64)
