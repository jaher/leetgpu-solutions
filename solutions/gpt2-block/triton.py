# GPT-2 block (LeetGPU #74, hard) — Triton on the GB10 (sm_121).
# Pipeline of simple kernels (torch matmuls for the GEMMs — fp32
# 'highest' precision; custom Triton for LN, flash attention, GELU):
#   LN1 (thread per row, Welford-free two-pass mean/var in fp32)
#   QKV/attn-proj/fc/proj GEMMs via torch.matmul + bias
#   12-head non-causal flash SDPA (heads = column slices of QKV,
#     scale 0.125) — the #53 kernel without the causal mask
#   residual adds + GELU tanh elementwise
# Weight offsets per the statement table.
import torch
import triton
import triton.language as tl

C, H, DK, F = 768, 12, 64, 3072
W_G1, W_B1 = 0, 768
W_WQKV = 1536
W_WATTN = 1773312
W_G2, W_B2 = 2363904, 2364672
W_WFC = 2365440
W_WPROJ = 4727808


@triton.jit
def _ln_kernel(x_ptr, g_ptr, b_ptr, o_ptr, T, C: tl.constexpr):
    # C = 768 is not a power of two — tl.arange requires one, so use a
    # 1024-wide masked column range (masked lanes contribute 0 to the
    # sums via other=0, keeping mean/var exact)
    row = tl.program_id(0)
    cols = tl.arange(0, 1024)
    cmask = cols < C
    z = tl.load(x_ptr + row * C + cols, mask=cmask, other=0.0)
    mu = tl.sum(z, axis=0) / C
    diff = tl.where(cmask, z - mu, 0.0)
    var = tl.sum(diff * diff, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + 1e-5)
    g = tl.load(g_ptr + cols, mask=cmask, other=0.0)
    b = tl.load(b_ptr + cols, mask=cmask, other=0.0)
    tl.store(o_ptr + row * C + cols, diff * rstd * g + b, mask=cmask)


@triton.jit
def _attn_kernel(qkv_ptr, o_ptr, T,
                 BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # one program per (head, query block): non-causal flash over all T
    h = tl.program_id(0)
    pm = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < T
    rd = tl.arange(0, BD)
    qbase = h * 64                      # Q cols [h*64, h*64+64)
    kbase = 768 + h * 64
    vbase = 1536 + h * 64
    qv = tl.load(qkv_ptr + rm[:, None] * 2304 + qbase + rd[None, :],
                 mask=mmask[:, None], other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, T, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < T
        kt = tl.load(qkv_ptr + rn[:, None] * 2304 + kbase + rd[None, :],
                     mask=nmask[:, None], other=0.0)
        sc = tl.dot(qv, tl.trans(kt), input_precision="ieee") * 0.125
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(qkv_ptr + rn[:, None] * 2304 + vbase + rd[None, :],
                     mask=nmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * 768 + qbase + rd[None, :], o,
             mask=mmask[:, None])


@triton.jit
def _gelu_kernel(x_ptr, o_ptr, n):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0)
    inner = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    # tanh via exp: tanh(z) = 1 - 2/(exp(2z)+1)
    e2 = tl.exp(2.0 * inner)
    th = 1.0 - 2.0 / (e2 + 1.0)
    tl.store(o_ptr + i, 0.5 * x * (1.0 + th), mask=m)


def _add(a, b):
    return a + b


def solve(x: torch.Tensor, weights: torch.Tensor,
          output: torch.Tensor, seq_len: int):
    T = seq_len
    w = weights
    xhat = torch.empty(T, C, device="cuda", dtype=torch.float32)
    _ln_kernel[(T,)](x, w[W_G1:], w[W_B1:], xhat, T, C=C, num_warps=4)
    qkv = xhat @ w[W_WQKV:W_WQKV + C * 2304].view(C, 2304) + \
        w[W_WQKV + C * 2304:W_WQKV + C * 2304 + 2304]
    attn = torch.empty(T, C, device="cuda", dtype=torch.float32)
    BD = 64
    _attn_kernel[(H, (T + 31) // 32)](qkv, attn, T, BD=BD, BM=32, BN=64,
                                      num_warps=4)
    proj = attn @ w[W_WATTN:W_WATTN + C * C].view(C, C) + \
        w[W_WATTN + C * C:W_WATTN + C * C + C]
    x1 = x + proj
    xhat2 = torch.empty(T, C, device="cuda", dtype=torch.float32)
    _ln_kernel[(T,)](x1, w[W_G2:], w[W_B2:], xhat2, T, C=C, num_warps=4)
    fcn = xhat2 @ w[W_WFC:W_WFC + C * F].view(C, F) + \
        w[W_WFC + C * F:W_WFC + C * F + F]
    fcg = torch.empty_like(fcn)
    _gelu_kernel[((T * F + 1023) // 1024,)](fcn, fcg, T * F, num_warps=4)
    proj2 = fcg @ w[W_WPROJ:W_WPROJ + F * C].view(F, C) + \
        w[W_WPROJ + F * C:W_WPROJ + F * C + C]
    output.copy_(x1 + proj2)
