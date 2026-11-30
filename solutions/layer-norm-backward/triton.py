# Layer Norm Backward (LeetGPU #144, medium) — Triton.
# Three kernels (mean/rstd SAVED from the forward pass, not recomputed):
#   _dx_kernel: one program per row, 3 passes over C in 1024-lane fp64
#     tiles: xhat, mean(g), mean(g·xhat), then dx.
#   _dgamma/_dbeta kernels: one program per column-chunk, strided row
#     loop with fp64 per-lane accumulation.
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _dx_kernel(x_ptr, dy_ptr, g_ptr, m_ptr, r_ptr, dx_ptr, C,
               BLOCK_C: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    mu = tl.load(m_ptr + i).to(tl.float64)
    r = tl.load(r_ptr + i).to(tl.float64)
    mg = tl.zeros((), dtype=tl.float64)
    mgx = tl.zeros((), dtype=tl.float64)
    for c0 in range(0, C, BLOCK_C):
        cv = c0 + offs
        cm = cv < C
        xv = tl.load(x_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float64)
        dyv = tl.load(dy_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float64)
        gv = tl.load(g_ptr + cv, mask=cm, other=0.0).to(tl.float64)
        g = dyv * gv
        xhat = (xv - mu) * r
        mg += tl.sum(g, axis=0)
        mgx += tl.sum(g * xhat, axis=0)
    mg = mg / C
    mgx = mgx / C
    for c0 in range(0, C, BLOCK_C):
        cv = c0 + offs
        cm = cv < C
        xv = tl.load(x_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float64)
        dyv = tl.load(dy_ptr + i * C + cv, mask=cm, other=0.0).to(tl.float64)
        gv = tl.load(g_ptr + cv, mask=cm, other=0.0).to(tl.float64)
        g = dyv * gv
        xhat = (xv - mu) * r
        out = r * (g - mg - xhat * mgx)
        tl.store(dx_ptr + i * C + cv, out.to(tl.float32), mask=cm)


@triton.jit
def _dgamma_kernel(x_ptr, dy_ptr, m_ptr, r_ptr, dg_ptr, N, C,
                   BLOCK_C: tl.constexpr):
    c0 = tl.program_id(0) * BLOCK_C
    offs = c0 + tl.arange(0, BLOCK_C)
    cm = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float64)
    for i in range(0, N):
        mu = tl.load(m_ptr + i).to(tl.float64)
        r = tl.load(r_ptr + i).to(tl.float64)
        xv = tl.load(x_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float64)
        dyv = tl.load(dy_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float64)
        acc += dyv * ((xv - mu) * r)
    tl.store(dg_ptr + offs, acc.to(tl.float32), mask=cm)


@triton.jit
def _dbeta_kernel(dy_ptr, db_ptr, N, C, BLOCK_C: tl.constexpr):
    c0 = tl.program_id(0) * BLOCK_C
    offs = c0 + tl.arange(0, BLOCK_C)
    cm = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float64)
    for i in range(0, N):
        dyv = tl.load(dy_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float64)
        acc += dyv
    tl.store(db_ptr + offs, acc.to(tl.float32), mask=cm)


def solve(x, dy, gamma, mean, rstd, dx, dgamma, dbeta, N, C):
    BLOCK_C = 1024
    _dx_kernel[(N,)](x, dy, gamma, mean, rstd, dx, C, BLOCK_C)
    _dgamma_kernel[((C + BLOCK_C - 1) // BLOCK_C,)](x, dy, mean, rstd,
                                                    dgamma, N, C, BLOCK_C)
    _dbeta_kernel[((C + BLOCK_C - 1) // BLOCK_C,)](dy, dbeta, N, C,
                                                   BLOCK_C)
