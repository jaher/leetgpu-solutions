# Kimi Delta Attention (LeetGPU #120, medium) — Triton.
# Per batch the recurrence is sequential over t; parallelism comes
# from d (state is d x d, one program per batch owning the WHOLE
# state as a d x d fp64 register block, d <= 128):
#   S = S * a[:, None] - (beta k) outer(k) @ S + (beta k) outer(v)
#   o_t = S^T q_t  →  o[t, i] = Σ_j S[j, i] q[j]
# One program per batch, t-loop inside; all state updates in fp64
# registers via tl.dot on (d, d) blocks (d padded to 16/32 as needed).
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _kda_kernel(q_ptr, k_ptr, v_ptr, a_ptr, b_ptr, o_ptr,
                T, d, BD: tl.constexpr):
    b = tl.program_id(0)
    offs_i = tl.arange(0, BD)
    offs_j = tl.arange(0, BD)
    mi = offs_i < d
    mj = offs_j < d
    S = tl.zeros((BD, BD), dtype=tl.float64)
    for t in range(0, T):
        a = tl.load(a_ptr + (b * T + t) * d + offs_i, mask=mi,
                    other=0.0).to(tl.float64)
        bt = tl.load(b_ptr + b * T + t).to(tl.float64)
        k = tl.load(k_ptr + (b * T + t) * d + offs_j, mask=mj,
                    other=0.0).to(tl.float64)
        v = tl.load(v_ptr + (b * T + t) * d + offs_i, mask=mi,
                    other=0.0).to(tl.float64)
        # decay rows: S * a[:, None]
        S = S * a[:, None]
        # delta: S -= beta * k outer(k^T S); (k^T S)[j] = Σ_i k[i] S[i, j]
        kS = tl.sum(k[:, None] * S, axis=0)              # (BD,)
        S = S - bt * k[:, None] * kS[None, :]
        # insert: S += beta * k outer(v)
        S = S + bt * k[:, None] * v[None, :]
        # output: o[t, i] = Σ_j S[j, i] q[j]
        q = tl.load(q_ptr + (b * T + t) * d + offs_j, mask=mj,
                    other=0.0).to(tl.float64)
        o = tl.sum(S * q[:, None], axis=0)               # (BD,)
        tl.store(o_ptr + (b * T + t) * d + offs_i, o.to(tl.float32),
                 mask=mi)


def solve(Q, K, V, alpha, beta, output, B, T, d):
    BD = 128
    _kda_kernel[(B,)](Q, K, V, alpha, beta, output, T, d, BD)
