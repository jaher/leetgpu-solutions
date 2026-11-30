# Gated Attention (LeetGPU #147, hard) — Triton.
# Three kernels:
#   _gate_kernel: G = X @ W_g — thread per (m, n-tile of 128), fp64
#     dot over d_model, sigmoid in fp64.
#   _attn_kernel: thread per (head, query row) — the #53 three-pass
#     causal template over full M (KEEP mask j <= i), head column
#     slices at h*dk; output head_j written pre-gate.
#   _mul_kernel: output = head ⊙ sigmoid(G) elementwise.
# fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_kernel(x_ptr, w_ptr, g_ptr, DM, BLOCK_N: tl.constexpr):
    m = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    nm = offs_n < DM
    acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
    for k0 in range(0, DM, 64):
        kv = k0 + tl.arange(0, 64)
        km = kv < DM
        xv = tl.load(x_ptr + m * DM + kv, mask=km, other=0.0).to(tl.float64)
        wv = tl.load(w_ptr + kv[:, None] * DM + offs_n[None, :],
                     mask=km[:, None] & nm[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(xv[:, None] * wv, axis=0)
    o = 1.0 / (1.0 + tl.exp(-acc))
    tl.store(g_ptr + m * DM + offs_n, o.to(tl.float32), mask=nm)


@triton.jit
def _attn_kernel(q_ptr, k_ptr, v_ptr, o_ptr, M, DM, dk, scale):
    # thread per (head, query row): flat t = head * M + i
    t = tl.program_id(0)
    i = t % M
    j = t // M
    off = j * dk
    offs_d = tl.arange(0, 128)
    dm = offs_d < dk
    q = tl.load(q_ptr + i * DM + off + offs_d, mask=dm, other=0.0).to(tl.float64)
    # pass 1: row max over keys 0..i (causal)
    mx = tl.full((), -1e30, dtype=tl.float64)
    for n in range(0, i + 1):
        acc = tl.sum(q * tl.load(k_ptr + n * DM + off + offs_d,
                                 mask=dm, other=0.0).to(tl.float64), axis=0)
        sc = acc * scale
        if sc > mx:
            mx = sc
    # pass 2: z
    z = tl.zeros((), dtype=tl.float64)
    for n in range(0, i + 1):
        acc = tl.sum(q * tl.load(k_ptr + n * DM + off + offs_d,
                                 mask=dm, other=0.0).to(tl.float64), axis=0)
        z += tl.exp(acc * scale - mx)
    # pass 3: V accumulator
    acc = tl.zeros((128,), dtype=tl.float64)
    for n in range(0, i + 1):
        acc2 = tl.sum(q * tl.load(k_ptr + n * DM + off + offs_d,
                                  mask=dm, other=0.0).to(tl.float64), axis=0)
        w = tl.exp(acc2 * scale - mx)
        acc += w * tl.load(v_ptr + n * DM + off + offs_d, mask=dm,
                           other=0.0).to(tl.float64)
    tl.store(o_ptr + i * DM + off + offs_d, (acc / z).to(tl.float32),
             mask=dm)


@triton.jit
def _mul_kernel(h_ptr, g_ptr, o_ptr, P, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < P
    hv = tl.load(h_ptr + p, mask=m, other=0.0).to(tl.float64)
    gv = tl.load(g_ptr + p, mask=m, other=0.0).to(tl.float64)
    tl.store(o_ptr + p, (hv * gv).to(tl.float32), mask=m)


def solve(Q, K, V, X, W_g, output, M, d_model, h):
    dk = d_model // h
    dev = Q.device
    g = torch.empty(M, d_model, dtype=torch.float32, device=dev)
    head = torch.empty(M, d_model, dtype=torch.float32, device=dev)
    _gate_kernel[(M, (d_model + 127) // 128)](X, W_g, g, d_model, 128)
    _attn_kernel[(h * M,)](Q, K, V, head, M, d_model, dk,
                           1.0 / (dk ** 0.5))
    _mul_kernel[((M * d_model + 1023) // 1024,)](head, g, output,
                                                 M * d_model, 1024)
