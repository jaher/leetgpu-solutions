# Sliding window self-attention (LeetGPU #59, hard) — Triton on the
# GB10 (sm_121). One program per query row: stream the CLAMPED key
# window [max(0,m-w), min(M-1,m+w)] in BN-chunks with flash online
# softmax — same skeleton as #53 but the tile range is the window,
# not the causal prefix, and both edges clamp. Window <= 32 means at
# most 65 keys: a single BN=64 tile covers every window except
# w=32 (65 keys) which fits BN=128; use BN=128 unconditionally and
# mask out-of-window keys with the KEEP form (lo <= j <= hi).
# fp32 ieee dots; BD padded for odd d.
import torch
import triton
import triton.language as tl


@triton.jit
def _swa_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, d, w, scale,
                BD: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    rd = tl.arange(0, BD)
    dmask = rd < d
    qv = tl.load(q_ptr + m * d + rd, mask=dmask, other=0.0)
    lo = tl.maximum(m - w, 0)
    hi = tl.minimum(m + w, M - 1)
    m_i = tl.full((), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((BD,), dtype=tl.float32)
    BN2: tl.constexpr = 128
    for n0 in range(lo, hi + 1, BN2):
        rn = n0 + tl.arange(0, BN2)
        nmask = rn <= hi
        kt = tl.load(k_ptr + rn[:, None] * d + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        sc = tl.sum(qv[None, :] * kt, axis=1) * scale
        # keep-form window mask (the #104 lesson): keys outside
        # [lo, hi] or beyond M get -inf
        keep = (rn >= lo) & nmask
        sc = tl.where(keep, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        vv = tl.load(v_ptr + rn[:, None] * d + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        m_i = m_new
    o = acc / l_i
    tl.store(o_ptr + m * d + rd, o, mask=dmask)


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int, window_size: int):
    scale = 1.0 / (d ** 0.5)
    BD = max(16, triton.next_power_of_2(d))
    _swa_kernel[(M,)](Q, K, V, output, M, d, window_size, scale,
                      BD=BD, BN=128, num_warps=4)
