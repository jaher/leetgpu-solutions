# Softmax attention (LeetGPU #6) — Triton on the GB10 (sm_121).
# Fused flash-style kernel: one program per (BLOCK_M query rows); loops
# over K/V in BLOCK_N tiles — running max/sum online softmax (no M-sized
# attn materialization), ieee tl.dot for the score and PV products
# (fp32 inputs, 1e-4 tolerance => tf32 default fails).
import torch
import triton
import triton.language as tl


@triton.jit
def _flash_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, N, d, scale,
                  BM: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr):
    pid_m = tl.program_id(0)
    rm = pid_m * BM + tl.arange(0, BM)
    rd = tl.arange(0, BD)
    mmask = rm < M
    dmask = rd < d
    # load Q tile (BM, BD)
    q = tl.load(q_ptr + rm[:, None] * d + rd[None, :],
                mask=mmask[:, None] & dmask[None, :], other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        k = tl.load(k_ptr + rn[:, None] * d + rd[None, :],
                    mask=nmask[:, None] & dmask[None, :], other=0.0)
        # scores (BM, BN): Q @ K^T — dot over d
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        s = tl.where(nmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        v = tl.load(v_ptr + rn[:, None] * d + rd[None, :],
                    mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc + tl.dot(p.to(tl.float32), v, input_precision="ieee")
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * d + rd[None, :], acc,
             mask=mmask[:, None] & dmask[None, :])


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, m: int, n: int, d: int):
    BM, BN, BD = 32, 32, 128
    while BD < d:
        BD *= 2
    scale = 1.0 / (d ** 0.5)
    grid = ((m + BM - 1) // BM,)
    _flash_kernel[grid](q, k, v, out, m, n, d, scale,
                        BM=BM, BN=BN, BD=BD, num_warps=4, num_stages=3)
