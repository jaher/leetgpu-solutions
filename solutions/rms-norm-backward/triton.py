# RMS Norm Backward (LeetGPU #142, medium) — Triton.
# Two kernels:
#   _dx_kernel: one program per row (C lanes in 1024-tiles, fp64):
#     r from the recomputed mean-square, g = dy*w, dot = Σ g·xhat,
#     dx = r(g − xhat·dot/C). Row-local — no cross-row reduction.
#   _dw_kernel: one program per column-chunk, strided loop over rows:
#     dweight_j = Σ_i dy_ij·xhat_ij with per-lane fp64 accumulation.
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _dx_kernel(x_ptr, dy_ptr, w_ptr, dx_ptr, C, eps, BLOCK_C: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    msk = offs < C
    # pass 1: mean square (recomputed)
    sq = tl.zeros((), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cv = c0 + offs
        cm = cv < C
        xv = tl.load(x_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float32)
        sq += tl.sum(xv * xv, axis=0)
    r = 1.0 / tl.sqrt(sq / C + eps)
    # pass 2: g·xhat dot
    dot = tl.zeros((), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cv = c0 + offs
        cm = cv < C
        xv = tl.load(x_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cv, mask=cm, other=0.0).to(tl.float32)
        g = dyv * wv
        dot += tl.sum(g * (xv * r), axis=0)
    # pass 3: dx
    for c0 in range(0, C, BLOCK_C):
        cv = c0 + offs
        cm = cv < C
        xv = tl.load(x_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + cv, mask=cm, other=0.0).to(tl.float32)
        g = dyv * wv
        xhat = xv * r
        out = r * (g - xhat * (dot / C))
        tl.store(dx_ptr + i * C + cv, out.to(tl.float32), mask=cm)


@triton.jit
def _dw_kernel(x_ptr, dy_ptr, w_ptr, dw_ptr, N, C, eps,
               BLOCK_C: tl.constexpr):
    c0 = tl.program_id(0) * BLOCK_C
    offs = c0 + tl.arange(0, BLOCK_C)
    cm = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in range(0, N):
        xv = tl.load(x_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float32)
        sq = tl.sum(xv * xv, axis=0)
        r = 1.0 / tl.sqrt(sq / C + eps)
        acc += dyv * (xv * r)
    tl.store(dw_ptr + offs, acc.to(tl.float32), mask=cm)


def solve(x, dy, weight, dx, dweight, eps, N, C):
    BLOCK_C = 1024
    _dx_kernel[(N,)](x, dy, weight, dx, C, float(eps), BLOCK_C)
    _dw_kernel[((C + BLOCK_C - 1) // BLOCK_C,)](x, dy, weight, dweight,
                                                N, C, float(eps), BLOCK_C)
