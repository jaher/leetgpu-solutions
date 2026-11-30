# Fused Residual Add and LayerNorm with Saved Statistics (LeetGPU #143,
# hard) — Triton. One program per row: h = x + residual stored once,
# fp64 mean/biased-var (two passes, masked lanes zeroed before
# squaring — the #131 lesson), r, y = (h-mu)*r*gamma + beta. All four
# outputs written.
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x_ptr, res_ptr, g_ptr, b_ptr, y_ptr, rout_ptr,
                  mu_ptr, r_ptr, C, eps, BLOCK_C: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_C)
    cm = offs < C
    xv = tl.load(x_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float64)
    rv = tl.load(res_ptr + i * C + offs, mask=cm, other=0.0).to(tl.float64)
    h = xv + rv
    tl.store(rout_ptr + i * C + offs, h.to(tl.float32), mask=cm)
    mu = tl.sum(tl.where(cm, h, 0.0), axis=0) / C
    df = tl.where(cm, h - mu, 0.0)
    var = tl.sum(df * df, axis=0) / C
    r = 1.0 / tl.sqrt(var + eps)
    tl.store(mu_ptr + i, mu)
    tl.store(r_ptr + i, r)
    gv = tl.load(g_ptr + offs, mask=cm, other=0.0).to(tl.float64)
    bv = tl.load(b_ptr + offs, mask=cm, other=0.0).to(tl.float64)
    y = (h - mu) * r * gv + bv
    tl.store(y_ptr + i * C + offs, y.to(tl.float32), mask=cm)


def solve(x, residual, gamma, beta, y, residual_out, mean, rstd, eps,
          N, C):
    BLOCK_C = 1024
    _fused_kernel[(N,)](x, residual, gamma, beta, y, residual_out,
                        mean, rstd, C, float(eps), BLOCK_C)
