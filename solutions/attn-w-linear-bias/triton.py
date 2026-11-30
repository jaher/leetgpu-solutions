# Attention with linear biases (LeetGPU #55) — Triton on the GB10.
# attn = softmax_dim1(Q·K^T/sqrt(d) + alpha*(m-n)) @ V. Flash-style
# online softmax (the softmax-attention #6 structure) with the ALiBi
# bias folded into the score: s = dot(q,k)/sqrt(d) + alpha*(mq - nk).
# One program per (query block, d-block); fp32 ieee dot (no tf32).
import torch
import triton
import triton.language as tl


@triton.jit
def _alibi_attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr,
                       m, n, d, alpha,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                       BD: tl.constexpr):
    pm = tl.program_id(0)
    pd = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rd = pd * BD + tl.arange(0, BD)
    mmask = rm < m
    dmask = rd < d
    scale = 1.0 / tl.sqrt(d.to(tl.float32))
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, n, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < n
        s = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < d
            q = tl.load(q_ptr + rm[:, None] * d + rk[None, :],
                        mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + rn[:, None] * d + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            s = tl.dot(q, tl.trans(kt), s, input_precision="ieee")
        mq = rm.to(tl.float32)[:, None]
        nk = rn.to(tl.float32)[None, :]
        s = s * scale + alpha * (mq - nk)
        s = tl.where(nmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha_c = tl.exp(m_i - m_new)
        l_i = l_i * alpha_c + tl.sum(p, axis=1)
        v = tl.load(v_ptr + rn[:, None] * d + rd[None, :],
                    mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha_c[:, None] + tl.dot(p.to(tl.float32), v,
                                              input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * d + rd[None, :], o,
             mask=mmask[:, None] & dmask[None, :])


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, m: int, n: int, d: int, alpha: float):
    BM, BN, BK, BD = 64, 64, 32, 64
    grid = ((m + BM - 1) // BM, (d + BD - 1) // BD)
    _alibi_attn_kernel[grid](q, k, v, out, m, n, d, alpha,
                             BM=BM, BN=BN, BK=BK, BD=BD, num_warps=4)
