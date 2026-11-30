# Grouped Query Attention (LeetGPU #80) — Triton on the GB10 (sm_121).
# Flash-style online softmax per (query head, query-block, d-block),
# attending to the FULL sequence (no causal mask) of the head's KV
# head (kv = qh // groups). fp32 ieee dot (the tf32 default fails
# 1e-4-toleranced fp32 attention — the matrix-multiplication lesson).
import torch
import triton
import triton.language as tl


@triton.jit
def _gqa_kernel(q_ptr, k_ptr, v_ptr, o_ptr,
                qh, kvh, s, d, groups,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                BD: tl.constexpr):
    ph = tl.program_id(0)
    pm = tl.program_id(1)
    pd = tl.program_id(2)
    kv = ph // groups
    rm = pm * BM + tl.arange(0, BM)
    rd = pd * BD + tl.arange(0, BD)
    mmask = rm < s
    dmask = rd < d
    scale = 1.0 / tl.sqrt(d.to(tl.float32))
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, s, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < s
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < d
            qv = tl.load(q_ptr + (ph * s + rm[:, None]) * d + rk[None, :],
                         mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + (kv * s + rn[:, None]) * d + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + (kv * s + rn[:, None]) * d + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + (ph * s + rm[:, None]) * d + rd[None, :], out,
             mask=mmask[:, None] & dmask[None, :])


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, num_q_heads: int, num_kv_heads: int,
          seq_len: int, head_dim: int):
    groups = num_q_heads // num_kv_heads
    BM, BN, BK, BD = 32, 64, 32, 64
    grid = (num_q_heads,
            (seq_len + BM - 1) // BM,
            (head_dim + BD - 1) // BD)
    _gqa_kernel[grid](q, k, v, out, num_q_heads, num_kv_heads, seq_len,
                      head_dim, groups, BM=BM, BN=BN, BK=BK, BD=BD,
                      num_warps=4)
