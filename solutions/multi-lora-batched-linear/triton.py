# Multi-LoRA Batched Linear (LeetGPU #133, medium) — Triton.
# Two kernels:
#   _base_kernel: y = x @ W — block GEMM, (T, N) in (BT=16, BN=64)
#     tiles with K-chunks of 64, fp64 accumulate.
#   _lora_kernel: one program per (t, n-chunk): a = adapter_ids[t];
#     if a >= 0, accumulate scale·Σ_r (Σ_k x[t,k]·A[a,k,r])·B[a,r,n]
#     over the chunk's N lanes (R ≤ 64, K-chunks of 64 fp64).
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _base_kernel(x_ptr, w_ptr, y_ptr, T, K, N,
                 BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    t0 = tl.program_id(0) * BT
    n0 = tl.program_id(1) * BN
    offs_t = t0 + tl.arange(0, BT)
    offs_n = n0 + tl.arange(0, BN)
    mt = offs_t < T
    mn = offs_n < N
    acc = tl.zeros((BT, BN), dtype=tl.float64)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < K
        xv = tl.load(x_ptr + offs_t[:, None] * K + offs_k[None, :],
                     mask=mt[:, None] & mk[None, :], other=0.0).to(tl.float64)
        wv = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                     mask=mk[:, None] & mn[None, :], other=0.0).to(tl.float64)
        acc += tl.dot(xv, wv)
    tl.store(y_ptr + offs_t[:, None] * N + offs_n[None, :],
             acc.to(tl.float32), mask=mt[:, None] & mn[None, :])


@triton.jit
def _lora_kernel(x_ptr, a_ptr, b_ptr, ids_ptr, y_ptr, K, N, R, scale,
                 BN: tl.constexpr, BK: tl.constexpr):
    t = tl.program_id(0)
    n0 = tl.program_id(1) * BN
    offs_n = n0 + tl.arange(0, BN)
    mn = offs_n < N
    a = tl.load(ids_ptr + t)
    if a >= 0:
        offs_r = tl.arange(0, 64)
        rm = offs_r < R
        # z[n] = Σ_r B[a, r, n] · Σ_k x[t,k]·A[a,k,r]
        acc = tl.zeros((BN,), dtype=tl.float64)
        for r0 in range(0, R, 64):
            rv = r0 + offs_r
            rmask = rv < R
            # inner: xA[r] = Σ_k x[t,k]·A[a,k,r] — K-chunks
            xA = tl.zeros((64,), dtype=tl.float64)
            for k0 in range(0, K, BK):
                offs_k = k0 + tl.arange(0, BK)
                mk = offs_k < K
                xv = tl.load(x_ptr + t * K + offs_k, mask=mk,
                             other=0.0).to(tl.float64)
                av = tl.load(a_ptr + a * K * R + offs_k[:, None] * R + rv[None, :],
                             mask=mk[:, None] & rmask[None, :],
                             other=0.0).to(tl.float64)
                xA += tl.sum(xv[:, None] * av, axis=0)
            bv = tl.load(b_ptr + a * R * N + rv[:, None] * N + offs_n[None, :],
                         mask=rmask[:, None] & mn[None, :],
                         other=0.0).to(tl.float64)
            acc += tl.sum(bv * xA[:, None], axis=0)
        yv = tl.load(y_ptr + t * N + offs_n, mask=mn, other=0.0).to(tl.float64)
        yv += scale * acc
        tl.store(y_ptr + t * N + offs_n, yv.to(tl.float32), mask=mn)


def solve(x, W, A, B, adapter_ids, y, scale, T, K, N, R, L):
    dev = x.device
    _base_kernel[((T + 15) // 16, (N + 63) // 64)](x, W, y, T, K, N,
                                                   16, 64, 64)
    _lora_kernel[(T, (N + 63) // 64)](x, A, B, adapter_ids, y, K, N, R,
                                      float(scale), 64, 64)
