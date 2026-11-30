# Variable-Length Causal Attention (LeetGPU #102) — Triton on the GB10
# (sm_121). Flash-style online softmax, one program per (sequence,
# query-block): the program reads its sequence bounds from cu_seqlens
# ON DEVICE (no host sync), streams keys [seq_start, seq_start+p] in
# BN chunks with the causal mask (key index <= query index), fp32 ieee
# dot over d in BK chunks, 2-D (BM, BD) accumulator over the d-tile
# (prefill shape — queries are a tile axis here, unlike paged decode).
# Row masks handle ragged tails; -inf masking for disallowed keys.
import torch
import triton
import triton.language as tl


@triton.jit
def _varlen_attn_kernel(q_ptr, k_ptr, v_ptr, cu_ptr, o_ptr, d, scale,
                        BD: tl.constexpr, BM: tl.constexpr,
                        BN: tl.constexpr, BK: tl.constexpr):
    s = tl.program_id(0)
    pm = tl.program_id(1)
    st = tl.load(cu_ptr + s)
    en = tl.load(cu_ptr + s + 1)
    L = en - st
    rm = pm * BM + tl.arange(0, BM)          # in-sequence query positions
    qmask = rm < L
    rd = tl.arange(0, BD)
    dmask = rd < d
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, L, BN):
        rn = n0 + tl.arange(0, BN)           # in-sequence key positions
        # causal: key position <= query position (within this sequence)
        kmask = rn < L
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, d, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < d
            qv = tl.load(q_ptr + (st + rm)[:, None] * d + rk[None, :],
                         mask=qmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + (st + rn)[:, None] * d + rk[None, :],
                         mask=kmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        allowed = kmask[None, :] & (rn[None, :] <= rm[:, None]) & qmask[:, None]
        sc = tl.where(allowed, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        # guard: rows with no allowed keys yet keep -inf -> exp(-inf-inf)
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vt = tl.load(v_ptr + (st + rn)[:, None] * d + rd[None, :],
                     mask=kmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vt,
                                            input_precision="ieee")
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + (st + rm)[:, None] * d + rd[None, :], out,
             mask=qmask[:, None] & dmask[None, :])


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          cu_seqlens: torch.Tensor, output: torch.Tensor, T: int, d: int,
          S: int):
    BD = 64
    BM = 32
    BN = 64
    BK = 32
    # grid sized for the LONGEST possible sequence per launch slot;
    # programs with empty ranges exit via the L=0 path (rm >= L masks)
    max_len = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    grid = (S, (max_len + BM - 1) // BM)
    _varlen_attn_kernel[grid](q, k, v, cu_seqlens, output, d,
                              1.0 / (d ** 0.5), BD=BD, BM=BM, BN=BN, BK=BK,
                              num_warps=4)
