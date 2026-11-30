# Attention with Sinks (LeetGPU #112, medium) — Triton.
# StreamingLLM attention: query i attends key j iff (j <= i) AND
# (j < num_sinks OR j >= i - window_size + 1). One program per query
# row, flash online softmax over the allowed key range: sinks [0, ns)
# then the window [max(ns, i-ws+1), i] (disjoint segments), classic
# m_i/l_i/acc rescale between segments and within tiles. fp32 I/O,
# fp64 accumulation (mirrors the CUDA reference at tol 1e-3).
import torch
import triton
import triton.language as tl


@triton.jit
def _sinks_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, N, ns, ws, scale,
                  BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < N
    q = tl.load(q_ptr + i * N + offs_d, mask=dm, other=0.0).to(tl.float64)
    m_i = tl.full((), -1e30, dtype=tl.float64)
    l_i = tl.full((), 0.0, dtype=tl.float64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    # segment 1: sinks [0, ns) — also capped by causality j <= i
    hi1 = ns
    if hi1 > i + 1:
        hi1 = i + 1
    # segment 2: window [max(ns, i-ws+1), i]
    lo2 = i - ws + 1
    if lo2 < ns:
        lo2 = ns
    if lo2 < 0:
        lo2 = 0
    for seg in range(2):
        if seg == 0:
            lo, hi = 0, hi1
        else:
            lo, hi = lo2, i + 1
        n = hi - lo
        if n > 0:
            for s0 in range(0, n, BLOCK_N):
                offs_j = lo + s0 + tl.arange(0, BLOCK_N)
                jm = offs_j < hi
                k = tl.load(k_ptr + offs_j[:, None] * N + offs_d[None, :],
                            mask=jm[:, None] & dm[None, :],
                            other=0.0).to(tl.float64)
                sc = tl.sum(k * q[None, :], axis=1) * scale  # (BLOCK_N,)
                sc = tl.where(jm, sc, -1e30)
                m_new = tl.maximum(m_i, tl.max(sc, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(sc - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc = acc * alpha + tl.sum(
                    p[:, None] * tl.load(v_ptr + offs_j[:, None] * N + offs_d[None, :],
                                         mask=jm[:, None] & dm[None, :],
                                         other=0.0).to(tl.float64), axis=0)
                m_i = m_new
    o = acc / l_i
    tl.store(o_ptr + i * N + offs_d, o.to(tl.float32), mask=dm)


def solve(Q, K, V, num_sinks, window_size, output, M, d):
    scale = 1.0 / (d ** 0.5)
    BLOCK_D = 128 if d > 64 else 64
    BLOCK_N = 64
    _sinks_kernel[(M,)](Q, K, V, output, M, d, num_sinks, window_size,
                        scale, BLOCK_N, BLOCK_D)
