# Fused LayerNorm Linear GELU (LeetGPU #131, medium) — Triton.
# Three kernels (the fused epilogue split into stats + GEMM + epilogue
# — correctness-first structure):
#   _stats_kernel: one program per row — fp64 mean/var (biased) over K
#     in 1024-tiles; rstd stored.
#   _gemm_kernel: y_pre = xhat @ W — (BT=16, BN=64) tiles, K-chunks of
#     64; xhat recomputed on the fly from x, mean, rstd (+gamma/beta).
#   _epilogue_kernel: h += bias; y = h/2 (1 + erf(h/√2)) elementwise.
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _stats_kernel(x_ptr, mu_ptr, rstd_ptr, K, eps, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mu = tl.zeros((), dtype=tl.float64)
    for k0 in range(0, K, BLOCK_K):
        kv = k0 + offs
        km = kv < K
        xv = tl.load(x_ptr + i * K + kv, mask=km, other=0.0).to(tl.float64)
        mu += tl.sum(xv, axis=0)
    mu = mu / K
    var = tl.zeros((), dtype=tl.float64)
    for k0 in range(0, K, BLOCK_K):
        kv = k0 + offs
        km = kv < K
        xv = tl.load(x_ptr + i * K + kv, mask=km, other=0.0).to(tl.float64)
        df = tl.where(km, xv - mu, 0.0)
        var += tl.sum(df * df, axis=0)
    var = var / K
    tl.store(mu_ptr + i, mu)
    tl.store(rstd_ptr + i, 1.0 / tl.sqrt(var + eps))


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, g_ptr, b_ptr, mu_ptr, r_ptr, h_ptr,
                 K, N, M, BT: tl.constexpr, BN: tl.constexpr,
                 BK: tl.constexpr):
    t0 = tl.program_id(0) * BT
    n0 = tl.program_id(1) * BN
    offs_t = t0 + tl.arange(0, BT)
    offs_n = n0 + tl.arange(0, BN)
    mt = offs_t < M
    mn = offs_n < N
    acc = tl.zeros((BT, BN), dtype=tl.float64)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mk = offs_k < K
        xv = tl.load(x_ptr + offs_t[:, None] * K + offs_k[None, :],
                     mask=mt[:, None] & mk[None, :], other=0.0).to(tl.float64)
        mu = tl.load(mu_ptr + offs_t, mask=mt, other=0.0).to(tl.float64)
        r = tl.load(r_ptr + offs_t, mask=mt, other=0.0).to(tl.float64)
        gam = tl.load(g_ptr + offs_k, mask=mk, other=0.0).to(tl.float64)
        bet = tl.load(b_ptr + offs_k, mask=mk, other=0.0).to(tl.float64)
        xhat = (xv - mu[:, None]) * r[:, None] * gam[None, :] + bet[None, :]
        wv = tl.load(w_ptr + offs_k[:, None] * N + offs_n[None, :],
                     mask=mk[:, None] & mn[None, :], other=0.0).to(tl.float64)
        acc += tl.dot(xhat, wv)
    tl.store(h_ptr + offs_t[:, None] * N + offs_n[None, :],
             acc.to(tl.float32), mask=mt[:, None] & mn[None, :])


@triton.jit
def _epilogue_kernel(h_ptr, bias_ptr, o_ptr, MN, N, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < MN
    h = tl.load(h_ptr + p, mask=m, other=0.0).to(tl.float64)
    bv = tl.load(bias_ptr + p % N, mask=m, other=0.0).to(tl.float64)
    h = h + bv
    tl.store(o_ptr + p, (h * 0.5 * (1.0 + tl.math.erf(h * 0.7071067811865476)))
             .to(tl.float32), mask=m)


def solve(x, W, gamma, beta, bias, y, eps, M, K, N):
    dev = x.device
    mu = torch.empty(M, dtype=torch.float64, device=dev)
    rstd = torch.empty(M, dtype=torch.float64, device=dev)
    h = torch.empty(M, N, dtype=torch.float32, device=dev)
    _stats_kernel[(M,)](x, mu, rstd, K, float(eps), 1024)
    _gemm_kernel[((M + 15) // 16, (N + 63) // 64)](x, W, gamma, beta,
                                                   mu, rstd, h, K, N, M,
                                                   16, 64, 64)
    # bias + GELU epilogue (bias indexed per column)
    MN = M * N
    BLOCK = 1024
    _epilogue_kernel[((MN + BLOCK - 1) // BLOCK,)](h, bias, y, MN, N,
                                                   BLOCK)
