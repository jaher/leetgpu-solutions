# Differential Attention (LeetGPU #148, hard) — Triton.
# Thread per (head, query row) — 4 passes over the causal key range
# (max of s1, max of s2, then z = Σ exp(s1-m1)·exp? no — the two maps
# softmax SEPARATELY: z1 = Σ e^{s1-m1}, z2 = Σ e^{s2-m2}; then
# O = Σ (e^{s1-m1}/z1 − λ e^{s2-m2}/z2)·V, then the RMS norm over the
# 2d features of O (two sub-folds since the accumulator is split into
# the two halves... no — O has 2d features = the FULL V row width;
# one thread per (h, i) computes ALL 2d outputs? That's 2d ≤ 256
# outputs per thread — loop the feature dim in chunks of 128 inside
# the thread, recomputing s1/s2 per feature (the #96 redundancy
# pattern).
# Layout: thread per (h, i) — passes:
#   1: m1, m2 (scalars over the key range)
#   2: z1, z2
#   3: per feature chunk f: O[f] = Σ_t (e^{s1_t-m1}/z1 − λ e^{s2_t-m2}/z2)
#      · V[t, h, f]; accumulate sumsq; store (1-li)·O/√(sumsq/2d + 1e-5)
#      after the final chunk (sumsq needs ALL features — so a 4th pass
#      stores; sumsq folded in pass 3 fully, then pass 4 re-folds O...
#      simpler: store raw O to a scratch buffer? No scratch in
#      registers — recompute O per feature in pass 4 (the same
#      redundancy), normalize, store.
import torch
import triton
import triton.language as tl


@triton.jit
def _diffattn_kernel(q_ptr, k_ptr, v_ptr, lam_ptr, o_ptr, S, H, d,
                     lambda_init, BF: tl.constexpr):
    t = tl.program_id(0)
    i = t % S
    h = t // S
    lam = tl.load(lam_ptr + h).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.full((), d, dtype=tl.float32))
    offs_f = tl.arange(0, BF)
    # pass 1+2: maxes and z's for both maps (scalars)
    m1 = tl.full((), -1e30, dtype=tl.float32)
    m2 = tl.full((), -1e30, dtype=tl.float32)
    for n in range(0, i + 1):
        s1 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32) *
                    tl.load(k_ptr + (n * H + h) * 2 * d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32),
                    axis=0) * scale
        s2 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32) *
                    tl.load(k_ptr + (n * H + h) * 2 * d + d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32),
                    axis=0) * scale
        m1 = tl.maximum(m1, s1)
        m2 = tl.maximum(m2, s2)
    z1 = tl.zeros((), dtype=tl.float32)
    z2 = tl.zeros((), dtype=tl.float32)
    for n in range(0, i + 1):
        s1 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32) *
                    tl.load(k_ptr + (n * H + h) * 2 * d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32),
                    axis=0) * scale
        s2 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32) *
                    tl.load(k_ptr + (n * H + h) * 2 * d + d + offs_f,
                            mask=offs_f < d, other=0.0).to(tl.float32),
                    axis=0) * scale
        z1 += tl.exp(s1 - m1)
        z2 += tl.exp(s2 - m2)
    # pass 3: sumsq of O over all 2d features (recompute s per feature
    # chunk — the score dots are cheap relative to correctness)
    sumsq = tl.zeros((), dtype=tl.float32)
    for f0 in range(0, 2 * d, BF):
        fv = f0 + offs_f
        fm = fv < 2 * d
        acc = tl.zeros((BF,), dtype=tl.float32)
        for n in range(0, i + 1):
            s1 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32) *
                        tl.load(k_ptr + (n * H + h) * 2 * d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32),
                        axis=0) * scale
            s2 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32) *
                        tl.load(k_ptr + (n * H + h) * 2 * d + d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32),
                        axis=0) * scale
            w1 = tl.exp(s1 - m1) / z1
            w2 = tl.exp(s2 - m2) / z2
            acc += (w1 - lam * w2) * tl.load(
                v_ptr + (n * H + h) * 2 * d + fv, mask=fm,
                other=0.0).to(tl.float32)
        sumsq += tl.sum(tl.where(fm, acc * acc, 0.0), axis=0)
    rms = tl.sqrt(sumsq / (2 * d) + 1e-5)
    # pass 4: normalized output (recompute O per chunk)
    for f0 in range(0, 2 * d, BF):
        fv = f0 + offs_f
        fm = fv < 2 * d
        acc = tl.zeros((BF,), dtype=tl.float32)
        for n in range(0, i + 1):
            s1 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32) *
                        tl.load(k_ptr + (n * H + h) * 2 * d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32),
                        axis=0) * scale
            s2 = tl.sum(tl.load(q_ptr + (i * H + h) * 2 * d + d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32) *
                        tl.load(k_ptr + (n * H + h) * 2 * d + d + offs_f,
                                mask=offs_f < d, other=0.0).to(tl.float32),
                        axis=0) * scale
            w1 = tl.exp(s1 - m1) / z1
            w2 = tl.exp(s2 - m2) / z2
            acc += (w1 - lam * w2) * tl.load(
                v_ptr + (n * H + h) * 2 * d + fv, mask=fm,
                other=0.0).to(tl.float32)
        o = (1.0 - lambda_init) * acc / rms
        tl.store(o_ptr + (i * H + h) * 2 * d + fv, o.to(tl.float32),
                 mask=fm)


def solve(Q, K, V, lambdas, output, seq_len, num_heads, head_dim,
          lambda_init):
    S, H, d = seq_len, num_heads, head_dim
    _diffattn_kernel[(H * S,)](Q, K, V, lambdas, output, S, H, d,
                               float(lambda_init), 128)
