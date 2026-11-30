# Causal self-attention (LeetGPU #53, hard) — Triton on the GB10
# (sm_121). Flash online softmax over key tiles with the causal
# mask applied per tile: keys with j > i get -inf BEFORE the
# running max/sum update. One program per query row-block; tiles
# fully past the diagonal (n0 > rm_max) are skipped entirely — the
# loop bound is the per-block causal limit, so late blocks (long
# rows) stream more tiles than early ones. fp32 ieee dots.
import torch
import triton
import triton.language as tl


@triton.jit
def _causal_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, d, scale,
                   BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < M
    rd = tl.arange(0, BD)
    dmask = rd < d
    qv = tl.load(q_ptr + rm[:, None] * d + rd[None, :],
                 mask=mmask[:, None] & dmask[None, :], other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    # causal limit: this block's rows attend keys 0..rm_max
    hi = tl.minimum((pm + 1) * BM, M)
    for n0 in range(0, hi, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < M
        kt = tl.load(k_ptr + rn[:, None] * d + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        sc = tl.dot(qv, tl.trans(kt), input_precision="ieee") * scale
        # causal mask: key j visible only where j <= i (per row)
        sc = tl.where(nmask[None, :] & (rn[None, :] <= rm[:, None]),
                      sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + rn[:, None] * d + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * d + rd[None, :], o,
             mask=mmask[:, None] & dmask[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int):
    scale = 1.0 / (d ** 0.5)
    BD = max(16, triton.next_power_of_2(d))
    if BD <= 64:
        BM, BN = 32, 64
    elif BD <= 128:
        BM, BN = 32, 32
    else:
        BM, BN = 8, 32
    ns = 1 if BD > 128 else 2
    _causal_kernel[((M + BM - 1) // BM,)](Q, K, V, output, M, d, scale,
                                          BD=BD, BM=BM, BN=BN,
                                          num_warps=4, num_stages=ns)
