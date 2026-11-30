# Multi-Head Attention (LeetGPU #12) — Triton on the GB10 (sm_121).
# Flash-style online softmax, one program per (head, query-block): the
# head's column offset off = head*dk into the row-major (N, dm)
# tensors; keys stream in BN chunks with the head's dk-length dots in
# BK chunks (ieee), V accumulated in the (BM, BD) d-tile (BD >= dk up
# to 128; wide heads dk=512 fall back to... handled by BD=max(dk,64)
# — registers allow 512 at BM=16). fp32.
import torch
import triton
import triton.language as tl


@triton.jit
def _mha_kernel(q_ptr, k_ptr, v_ptr, o_ptr, N, dm, dk, scale,
                 off, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 BD: tl.constexpr):
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < N
    rd = tl.arange(0, BD)
    dmask = rd < dk
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        sc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, dk, BK):
            rk = k0 + tl.arange(0, BK)
            km = rk < dk
            qv = tl.load(q_ptr + rm[:, None] * dm + off + rk[None, :],
                         mask=mmask[:, None] & km[None, :], other=0.0)
            kt = tl.load(k_ptr + rn[:, None] * dm + off + rk[None, :],
                         mask=nmask[:, None] & km[None, :], other=0.0)
            sc = tl.dot(qv, tl.trans(kt), sc, input_precision="ieee")
        sc = sc * scale
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        p = tl.exp(sc - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + rn[:, None] * dm + off + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * dm + off + rd[None, :], out,
             mask=mmask[:, None] & dmask[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, N: int, d_model: int, h: int):
    dk = d_model // h
    scale = 1.0 / (dk ** 0.5)
    BD = max(64, dk)
    BM = 16 if dk > 128 else 32
    BN = 32 if dk > 128 else 64
    for head in range(h):
        off = head * dk
        _mha_kernel[((N + BM - 1) // BM,)](
            Q, K, V, output, N, d_model, dk, scale, off, BM=BM, BN=BN,
            BK=32, BD=BD, num_warps=4)
