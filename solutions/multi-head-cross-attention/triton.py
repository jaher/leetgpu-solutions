# Multi-head cross-attention (LeetGPU #26, hard) — Triton on the GB10
# (sm_121). Flash online-softmax SDPA, one program per (head, query
# row-block), streaming all N keys — the #12 MHA prefill pattern with
# M != N (K/V rows have their OWN row stride through the (pos, head,
# dim) layout: element [p,h,d] at ((p*H+h)*D + d), so per-head views
# of Q and K/V both use row stride H*D and column offset h*D). fp32
# ieee dots; D padded to BD >= D with zero-masked loads (odd D in the
# spec).
import torch
import triton
import triton.language as tl


@triton.jit
def _xattn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, N, H, D, scale, off,
                  BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    ph = tl.program_id(0)          # head
    pm = tl.program_id(1)          # query row block
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < M
    rd = tl.arange(0, BD)
    dmask = rd < D
    stride = H * D
    # Q tile (BM, BD) from rows rm, head ph
    qm = mmask[:, None] & dmask[None, :]
    qv = tl.load(q_ptr + rm[:, None] * stride + off + rd[None, :],
                 mask=qm, other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        kt = tl.load(k_ptr + rn[:, None] * stride + off + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        sc = tl.dot(qv, tl.trans(kt), input_precision="ieee") * scale
        sc = tl.where(nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + rn[:, None] * stride + off + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * stride + off + rd[None, :], o,
             mask=qm)


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, N: int, H: int, D: int):
    scale = 1.0 / (D ** 0.5)
    BD = max(16, triton.next_power_of_2(D))
    if BD <= 64:
        BM, BN = 32, 64
    elif BD <= 128:
        BM, BN = 32, 32
    else:
        BM, BN = 8, 32
    stride = H * D
    ns = 1 if BD > 128 else 2
    for h in range(H):
        _xattn_kernel[(H, (M + BM - 1) // BM)](
            Q, K, V, output, M, N, H, D, scale, h * D,
            BD=BD, BM=BM, BN=BN, num_warps=4, num_stages=ns)
