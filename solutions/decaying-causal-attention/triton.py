# Decaying causal attention (LeetGPU #92, medium) — Triton on the
# GB10 (sm_121). Tiled output: each program computes a (BM, BD) tile
# of the output for query rows rm — streaming key tiles rn <= rm_max
# (the causal bound, like #53), scoring with the KEEP-form decay
# mask (rn <= rm, weight gamma^(rm - rn) computed as
# exp((rm-rn) * log(gamma)) in fp64 — no pow underflow issues at
# N <= 8192), accumulating WITHOUT any softmax normalization (no
# m_i/l_i state — plain weighted sum). fp32 ieee dots.
import torch
import triton
import triton.language as tl


@triton.jit
def _decay_attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, N, D, log_g, scale,
                       BD: tl.constexpr, BM: tl.constexpr,
                       BN: tl.constexpr):
    pm = tl.program_id(0)
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < N
    rd = tl.arange(0, BD)
    dmask = rd < D
    qv = tl.load(q_ptr + rm[:, None] * D + rd[None, :],
                 mask=mmask[:, None] & dmask[None, :], other=0.0)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    hi = tl.minimum((pm + 1) * BM, N)
    for n0 in range(0, hi, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < N
        kt = tl.load(k_ptr + rn[:, None] * D + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        sc = tl.dot(qv, tl.trans(kt), input_precision="ieee") * scale
        # decay weight per (row, key): gamma^(rm - rn), keep-form
        age = (rm[:, None] - rn[None, :]).to(tl.float64)
        decay = tl.exp(age * log_g)          # log_g <= 0; age >= 0 in-window
        keep = nmask[None, :] & (rn[None, :] <= rm[:, None])
        w = tl.where(keep, decay.to(tl.float32), 0.0)
        vv = tl.load(v_ptr + rn[:, None] * D + rd[None, :],
                     mask=nmask[:, None] & dmask[None, :], other=0.0)
        acc += tl.dot(sc * w, vv, input_precision="ieee")
    tl.store(o_ptr + rm[:, None] * D + rd[None, :], acc,
             mask=mmask[:, None] & dmask[None, :])


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, seq_len: int, d_model: int,
          gamma: float):
    import math
    scale = 1.0 / (d_model ** 0.5)
    log_g = math.log(gamma)
    BD = max(16, triton.next_power_of_2(d_model))
    if BD <= 64:
        BM, BN = 32, 64
    elif BD <= 128:
        BM, BN = 32, 32
    else:
        BM, BN = 8, 32
    ns = 1 if BD > 128 else 2
    _decay_attn_kernel[((seq_len + BM - 1) // BM,)](
        Q, K, V, output, seq_len, d_model, log_g, scale,
        BD=BD, BM=BM, BN=BN, num_warps=4, num_stages=ns)
