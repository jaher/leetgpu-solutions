# Shared-Prefix Cascade Attention (LeetGPU #88) — Triton on the GB10
# (sm_121). One program per (b, h, query-block): flash-style online
# softmax over BOTH key sources in one loop — keys [0, P) from the
# shared prefix (Kp/Vp indexed by head only) then keys [P, P+i] from
# the per-sequence suffix with the causal mask (j - P <= i). The
# online-softmax rescaling merges the two sources exactly (running
# max/sum never needs the LSE trick explicitly). fp32 ieee dot.
import torch
import triton
import triton.language as tl


@triton.jit
def _sp_attn_kernel(q_ptr, kp_ptr, vp_ptr, ks_ptr, vs_ptr, o_ptr,
                    H, P, L, D, scale,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    BD: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pm = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)              # suffix query positions
    qmask = rm < L
    rd = tl.arange(0, BD)
    dmask = rd < D
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    qb = ((b * H + h) * L) * D                   # Q base for this (b,h)
    # ---- prefix keys: [0, P) ----
    for n0 in range(0, P, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < P
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < D
            qv = tl.load(q_ptr + qb + rm[:, None] * D + rk[None, :],
                         mask=qmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(kp_ptr + (h * P + rn)[:, None] * D + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        # V update single-shot full-width (the varlen #102 lesson: an
        # inner D-loop here would re-add the same tile D/BK times)
        vv = tl.load(vp_ptr + (h * P + rn)[:, None] * D + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    # ---- suffix keys: causal [0, i] of this sequence ----
    vb = ((b * H + h) * L) * D                   # K/V suffix base
    for n0 in range(0, L, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < L
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < D
            qv = tl.load(q_ptr + qb + rm[:, None] * D + rk[None, :],
                         mask=qmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(ks_ptr + vb + rn[:, None] * D + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        allowed = nmask[None, :] & (rn[None, :] <= rm[:, None]) & qmask[:, None]
        sc = tl.where(allowed, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(vs_ptr + vb + rn[:, None] * D + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + qb + rm[:, None] * D + rd[None, :], out,
             mask=qmask[:, None] & dmask[None, :])


def solve(Q: torch.Tensor, K_prefix: torch.Tensor, V_prefix: torch.Tensor,
          K_suffix: torch.Tensor, V_suffix: torch.Tensor,
          output: torch.Tensor, batch_size: int, num_heads: int,
          prefix_len: int, suffix_len: int, head_dim: int):
    BM, BN, BK, BD = 32, 64, 32, 128   # BD >= head_dim (<=128)
    grid = (batch_size, num_heads,
            (suffix_len + BM - 1) // BM)
    _sp_attn_kernel[grid](Q, K_prefix, V_prefix, K_suffix, V_suffix,
                          output, num_heads, prefix_len, suffix_len,
                          head_dim, 1.0 / (head_dim ** 0.5),
                          BM=BM, BN=BN, BK=BK, BD=BD, num_warps=4)
