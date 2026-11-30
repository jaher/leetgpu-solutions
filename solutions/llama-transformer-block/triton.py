# Llama transformer block (LeetGPU #93, hard) — Triton on the GB10
# (sm_121). Hybrid pipeline: custom Triton for RMSNorm (512-wide
# pow2 col range, fp32 two-pass), RoPE (thread per (row, half-head
# pair): a[c]*cos - b[c]*sin on pairs (c, c+32) within each 64-wide
# head), causal GQA flash attention (one program per (q-head, row
# block) with the K/V head chosen as qhead//4 — the #53 causal
# kernel with grouped K/V indexing), SwiGLU elementwise; torch
# matmuls (weights (out,in) => x @ W.t()) for the 6 GEMMs.
import torch
import triton
import triton.language as tl

C, DK, NQ, NKV, F, HALF = 512, 64, 8, 2, 1408, 32
L_W1, L_WQ, L_WK, L_WV = 0, 512, 262656, 328192
L_WO, L_W2 = 393728, 655872
L_WGATE, L_WUP, L_WDOWN = 656384, 1377280, 2098176


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, o_ptr, T, C: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    cm = cols < C
    z = tl.load(x_ptr + row * C + cols, mask=cm, other=0.0)
    ms = tl.sum(z * z, axis=0) / C
    rstd = 1.0 / tl.sqrt(ms + 1e-5)
    g = tl.load(w_ptr + cols, mask=cm, other=0.0)
    tl.store(o_ptr + row * C + cols, z * rstd * g, mask=cm)


@triton.jit
def _rope_kernel(qk_ptr, cos_ptr, sin_ptr, T, cols, HALF: tl.constexpr):
    # thread per (row, pair slot): pairs (c, c+32) within each
    # 64-wide head — flat t covers T * cols/2 slots
    t = tl.program_id(0) * 256 + tl.arange(0, 256)
    npairs = T * (cols // 2)
    m = t < npairs
    row = t // (cols // 2)
    p = t % (cols // 2)
    hb = (p // HALF) * 2 * HALF        # head base within the row
    c = p % HALF
    a_off = row * cols + hb + c
    b_off = a_off + HALF
    a = tl.load(qk_ptr + a_off, mask=m, other=0.0)
    b = tl.load(qk_ptr + b_off, mask=m, other=0.0)
    cs = tl.load(cos_ptr + row * HALF + c, mask=m, other=0.0)
    sn = tl.load(sin_ptr + row * HALF + c, mask=m, other=0.0)
    tl.store(qk_ptr + a_off, a * cs - b * sn, mask=m)
    tl.store(qk_ptr + b_off, a * sn + b * cs, mask=m)


@triton.jit
def _gqa_kernel(q_ptr, k_ptr, v_ptr, o_ptr, T, qkv_q, qkv_k, qkv_v,
                BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # one program per (q-head, row block); kv head = qhead // 4
    hq = tl.program_id(0)
    pm = tl.program_id(1)
    hkv = hq // 4
    rm = pm * BM + tl.arange(0, BM)
    mmask = rm < T
    rd = tl.arange(0, BD)
    qv = tl.load(q_ptr + rm[:, None] * qkv_q + hq * 64 + rd[None, :],
                 mask=mmask[:, None], other=0.0)
    m_i = tl.full((BM,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BM,), dtype=tl.float32)
    acc = tl.zeros((BM, BD), dtype=tl.float32)
    hi = tl.minimum((pm + 1) * BM, T)
    for n0 in range(0, hi, BN):
        rn = n0 + tl.arange(0, BN)
        nmask = rn < T
        kt = tl.load(k_ptr + rn[:, None] * qkv_k + hkv * 64 + rd[None, :],
                     mask=nmask[:, None], other=0.0)
        sc = tl.dot(qv, tl.trans(kt), input_precision="ieee") * 0.125
        sc = tl.where(nmask[None, :] & (rn[None, :] <= rm[:, None]),
                      sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        vv = tl.load(v_ptr + rn[:, None] * qkv_v + hkv * 64 + rd[None, :],
                     mask=nmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float32), vv,
                                            input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + rm[:, None] * 512 + hq * 64 + rd[None, :], o,
             mask=mmask[:, None])


@triton.jit
def _swiglu_kernel(g_ptr, u_ptr, o_ptr, n):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0)
    u = tl.load(u_ptr + i, mask=m, other=0.0)
    tl.store(o_ptr + i, g / (1.0 + tl.exp(-g)) * u, mask=m)


def solve(x: torch.Tensor, weights: torch.Tensor, cos: torch.Tensor,
          sin: torch.Tensor, output: torch.Tensor, seq_len: int):
    T = seq_len
    w = weights
    xhat = torch.empty(T, C, device="cuda", dtype=torch.float32)
    _rmsnorm_kernel[(T,)](x, w[L_W1:], xhat, T, C=C, num_warps=4)

    def mmtb(inmat, N, woff):
        Wm = w[woff:woff + N * inmat.shape[1]].view(N, inmat.shape[1])
        return inmat @ Wm.t()

    q = mmtb(xhat, NQ * DK, L_WQ).contiguous()
    k = mmtb(xhat, NKV * DK, L_WK).contiguous()
    v = mmtb(xhat, NKV * DK, L_WV).contiguous()
    _rope_kernel[((T * (NQ * DK) // 2 + 255) // 256,)](q, cos, sin, T,
                                                       NQ * DK, HALF=32,
                                                       num_warps=4)
    _rope_kernel[((T * (NKV * DK) // 2 + 255) // 256,)](k, cos, sin, T,
                                                        NKV * DK, HALF=32,
                                                        num_warps=4)
    attn = torch.empty(T, C, device="cuda", dtype=torch.float32)
    _gqa_kernel[(NQ, (T + 31) // 32)](q, k, v, attn, T, NQ * DK,
                                      NKV * DK, NKV * DK, BD=64, BM=32,
                                      BN=64, num_warps=4)
    proj = mmtb(attn, C, L_WO)
    x1 = x + proj
    xhat2 = torch.empty(T, C, device="cuda", dtype=torch.float32)
    _rmsnorm_kernel[(T,)](x1, w[L_W2:], xhat2, T, C=C, num_warps=4)
    gate = mmtb(xhat2, F, L_WGATE)
    up = mmtb(xhat2, F, L_WUP)
    h = torch.empty_like(gate)
    _swiglu_kernel[((T * F + 1023) // 1024,)](gate, up, h, T * F,
                                              num_warps=4)
    p2 = mmtb(h, C, L_WDOWN)
    output.copy_(x1 + p2)
