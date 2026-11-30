# Softcapped Sliding Window Attention (LeetGPU #152, hard) — Triton.
# Thread per (head h, query i): two passes over the window
# j in [max(0, i-w+1), i] — max of the softcapped scores, then z + the
# V-accumulator; cap * tanh(sc * scale / cap) per score (scale before
# cap); GQA head g = h // (Hq/Hkv); fp64, final divide.
import torch
import triton
import triton.language as tl


@triton.jit
def _swa_kernel(q_ptr, k_ptr, v_ptr, o_ptr, Hq, Hkv, S, D, W, cap,
                scale, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    g = h // (Hq // Hkv)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    q = tl.load(q_ptr + (h * S + i) * D + offs_d, mask=dm,
                other=0.0).to(tl.float64)
    lo = i - W + 1
    if lo < 0:
        lo = 0
    # pass 1: max over the window (softcapped scores are bounded by
    # cap, so start there)
    mx = tl.full((), -1e30, dtype=tl.float64)
    for j in range(lo, i + 1):
        kv = tl.load(k_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        sc = tl.sum(q * kv, axis=0) * scale
        s = cap * (2.0 / (1.0 + tl.exp(-2.0 * sc / cap)) - 1.0)
        if s > mx:
            mx = s
    # pass 2: z + V-accumulator
    z = tl.zeros((), dtype=tl.float64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for j in range(lo, i + 1):
        kv = tl.load(k_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        sc = tl.sum(q * kv, axis=0) * scale
        s = cap * (2.0 / (1.0 + tl.exp(-2.0 * sc / cap)) - 1.0)
        w = tl.exp(s - mx)
        z += w
        vv = tl.load(v_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        acc += w * vv
    tl.store(o_ptr + (h * S + i) * D + offs_d, (acc / z).to(tl.float32),
             mask=dm)


def solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim,
          window_size, softcap):
    Qw = Q.contiguous()
    Kw = K.contiguous()
    Vw = V.contiguous()
    _swa_kernel[(seq_len, num_q_heads)](
        Qw, Kw, Vw, output, num_q_heads, num_kv_heads, seq_len,
        head_dim, window_size, float(softcap),
        1.0 / (head_dim ** 0.5), triton.next_power_of_2(head_dim))
