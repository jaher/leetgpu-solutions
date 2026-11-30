# Paged KV-Cache Attention (LeetGPU #86) — Triton on the GB10 (sm_121).
# Decode attention over a paged KV cache. One program per (seq, head)
# produces ONE output row (D elements): online softmax over logical
# tokens in BT chunks — scalar running max/sum and a 1-D (BK,) D-vector
# accumulator; per chunk the BT token weights are folded with
# tl.sum(p[:, None] * vv, axis=0) (tokens are the REDUCTION axis here,
# unlike prefill flash attention where they're a tile axis). Physical
# block per token gathered from the table row; K/V loads use the
# ((phys*B + t%B) * H + h) * D base. ieee fp32 math.
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_kernel(q_ptr, kc_ptr, vc_ptr, bt_ptr, cl_ptr, o_ptr,
                       H, D, B, MB, scale,
                       BT: tl.constexpr, BK: tl.constexpr):
    s = tl.program_id(0)
    h = tl.program_id(1)
    L = tl.load(cl_ptr + s)
    rd = tl.arange(0, BK)
    qv = tl.load(q_ptr + (s * H + h) * D + rd, mask=rd < D, other=0.0)
    m_i = tl.full((), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((BK,), dtype=tl.float32)
    rt = tl.arange(0, BT)
    for t0 in range(0, L, BT):
        tpos = t0 + rt
        tmask = tpos < L
        phys = tl.load(bt_ptr + s * MB + tpos // B, mask=tmask, other=0)
        kbase = (((phys * B + tpos % B) * H + h)).to(tl.int64) * D
        # scores for this chunk: q . K[t] over D
        sc = tl.zeros((BT,), dtype=tl.float32)
        for k0 in range(0, D, BK):
            rd2 = k0 + rd
            dm = rd2 < D
            kv = tl.load(kc_ptr + kbase[:, None] + rd2[None, :],
                         mask=tmask[:, None] & dm[None, :], other=0.0)
            sc += tl.sum(qv[None, :] * kv, axis=1)
        sc = sc * scale
        sc = tl.where(tmask, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=0))
        p = tl.exp(sc - m_new)                      # (BT,)
        p = tl.where(tmask, p, 0.0)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        for k0 in range(0, D, BK):
            rd2 = k0 + rd
            dm = rd2 < D
            vv = tl.load(vc_ptr + kbase[:, None] + rd2[None, :],
                         mask=tmask[:, None] & dm[None, :], other=0.0)
            # fold the BT token weights into the 1-D D accumulator
            acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        m_i = m_new
    tl.store(o_ptr + (s * H + h) * D + rd, acc / l_i, mask=rd < D)


def solve(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
          block_table: torch.Tensor, context_lens: torch.Tensor,
          output: torch.Tensor, batch_size: int, num_heads: int,
          head_dim: int, block_size: int, max_blocks_per_seq: int):
    BT = 64
    BK = 128
    _paged_attn_kernel[(batch_size, num_heads)](
        q, k_cache, v_cache, block_table, context_lens, output,
        num_heads, head_dim, block_size, max_blocks_per_seq,
        1.0 / (head_dim ** 0.5), BT=BT, BK=BK, num_warps=4)
