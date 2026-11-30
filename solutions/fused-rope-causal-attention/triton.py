# Fused RoPE Causal Attention (LeetGPU #153, hard) — Triton.
# Thread per (head h, query i): rotate q_i with table row i on the
# fly (rotate-half: pair j <-> j+m), two passes over the causal prefix
# j = 0..i (max, then z + V-accumulator) rotating each key with row j
# per chunk; GQA head g = h // (Hq/Hkv); values NOT rotated; fp64,
# final divide. Inputs untouched (rotations in registers).
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_ca_kernel(q_ptr, k_ptr, v_ptr, c_ptr, s_ptr, o_ptr,
                    Hq, Hkv, S, D, scale, BLOCK_D: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    g = h // (Hq // Hkv)
    half = D // 2
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    # frequency j for this lane: j % half, partner (j + half) % D;
    # sign -1 for the first half (x0*c - x1*s), +1 for the second
    jj = offs_d % half
    c = tl.load(c_ptr + i * half + jj, mask=dm, other=0.0).to(tl.float64)
    s = tl.load(s_ptr + i * half + jj, mask=dm, other=0.0).to(tl.float64)
    x = tl.load(q_ptr + (h * S + i) * D + offs_d, mask=dm,
                other=0.0).to(tl.float64)
    xp = tl.load(q_ptr + (h * S + i) * D + ((offs_d + half) % D),
                 mask=dm, other=0.0).to(tl.float64)
    sgn = tl.where(offs_d < half, -1.0, 1.0).to(tl.float64)
    q = x * c + xp * s * sgn
    # pass 1: max over the causal prefix
    mx = tl.full((), -1e30, dtype=tl.float64)
    for j in range(0, i + 1):
        ck = tl.load(c_ptr + j * half + jj, mask=dm, other=0.0).to(tl.float64)
        sk = tl.load(s_ptr + j * half + jj, mask=dm, other=0.0).to(tl.float64)
        xk = tl.load(k_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        xkp = tl.load(k_ptr + (g * S + j) * D + ((offs_d + half) % D),
                      mask=dm, other=0.0).to(tl.float64)
        kv = xk * ck + xkp * sk * sgn
        sc = tl.sum(q * kv, axis=0) * scale
        if sc > mx:
            mx = sc
    # pass 2: z + V-accumulator
    z = tl.zeros((), dtype=tl.float64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float64)
    for j in range(0, i + 1):
        ck = tl.load(c_ptr + j * half + jj, mask=dm, other=0.0).to(tl.float64)
        sk = tl.load(s_ptr + j * half + jj, mask=dm, other=0.0).to(tl.float64)
        xk = tl.load(k_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        xkp = tl.load(k_ptr + (g * S + j) * D + ((offs_d + half) % D),
                      mask=dm, other=0.0).to(tl.float64)
        kv = xk * ck + xkp * sk * sgn
        sc = tl.sum(q * kv, axis=0) * scale
        w = tl.exp(sc - mx)
        z += w
        vv = tl.load(v_ptr + (g * S + j) * D + offs_d, mask=dm,
                     other=0.0).to(tl.float64)
        acc += w * vv
    tl.store(o_ptr + (h * S + i) * D + offs_d, (acc / z).to(tl.float32),
             mask=dm)


def solve(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len,
          head_dim):
    Qw = Q.contiguous()
    Kw = K.contiguous()
    Vw = V.contiguous()
    cw = cos.contiguous()
    sw = sin.contiguous()
    _rope_ca_kernel[(seq_len, num_q_heads)](
        Qw, Kw, Vw, cw, sw, output, num_q_heads, num_kv_heads, seq_len,
        head_dim, 1.0 / (head_dim ** 0.5),
        triton.next_power_of_2(head_dim))
