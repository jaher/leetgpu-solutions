# Fused QKV Projection with RoPE and KV Cache Update (LeetGPU #115,
# medium) — Triton. Decode step, two kernels:
#   1. _qkv_kernel: one program per row b, fp64 dot over d_model per
#      output column tile (W_qkv is (d_model, N), row-major — the dot
#      walks W columns; N = (Hq + 2*Hkv) * D).
#   2. _rope_scatter_kernel: one program per (b, head): applies the
#      rotate-half RoPE to the q head (writes Q_out) and the k head
#      (scatters into K_cache[b, h, pos]) and scatters v unrotated
#      into V_cache[b, h, pos]. cos/sin read from cos_sin_cache row
#      positions[b]: first D/2 entries cos, last D/2 sin.
# fp64 accumulation, fp32 I/O. Every other cache slot keeps its entry
# value (only the pos row is written).
import torch
import triton
import triton.language as tl


@triton.jit
def _qkv_kernel(x_ptr, w_ptr, o_ptr, DM, N, BLOCK_N: tl.constexpr,
                BLOCK_K: tl.constexpr):
    b = tl.program_id(0)
    offs_n = tl.arange(0, BLOCK_N)
    for n0 in range(0, N, BLOCK_N):
        nv = offs_n + n0
        nm = nv < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
        for k0 in range(0, DM, BLOCK_K):
            kv = k0 + tl.arange(0, BLOCK_K)
            km = kv < DM
            xv = tl.load(x_ptr + b * DM + kv, mask=km, other=0.0).to(tl.float64)
            wv = tl.load(w_ptr + kv[:, None] * N + nv[None, :],
                         mask=km[:, None] & nm[None, :],
                         other=0.0).to(tl.float64)
            acc += tl.sum(xv[:, None] * wv, axis=0)
        tl.store(o_ptr + b * N + nv, acc.to(tl.float32), mask=nm)


@triton.jit
def _rope_scatter_kernel(qkv_ptr, cs_ptr, pos_ptr, qo_ptr, kc_ptr, vc_ptr,
                         DM, HQ, HKV, D, N, SM,
                         BLOCK_HD: tl.constexpr):
    b = tl.program_id(0)
    hq = tl.program_id(1)          # 0..HQ-1: query heads
    offs = tl.arange(0, BLOCK_HD)  # BLOCK_HD = D (D <= 128, pow2 pad)
    dm = offs < D
    pos = tl.load(pos_ptr + b)
    half = D // 2
    # rotate-half, BOTH halves (lane j uses c/s at j % half and its
    # partner lane (j + half) % D — works for any even D, not just
    # powers of two):
    #   j < half:  o = t_j c_j - t_{j+half} s_j
    #   j >= half: o = t_j c_{j-half} + t_{j-half} s_{j-half}
    offs_c = offs % half
    offs_p = (offs + half) % D
    c2 = tl.load(cs_ptr + pos * D + offs_c, mask=dm, other=0.0).to(tl.float64)
    s2 = tl.load(cs_ptr + pos * D + half + offs_c, mask=dm, other=0.0).to(tl.float64)
    is_lo = offs < half
    sgn = tl.where(is_lo, -1.0, 1.0)  # minus on the low half
    # query head hq: qkv column block [hq*D, (hq+1)*D)
    base = b * N + hq * D
    t = tl.load(qkv_ptr + base + offs, mask=dm, other=0.0).to(tl.float64)
    t_p = tl.load(qkv_ptr + base + offs_p, mask=dm, other=0.0).to(tl.float64)
    o = t * c2 + sgn * t_p * s2
    tl.store(qo_ptr + (b * HQ + hq) * D + offs, o.to(tl.float32), mask=dm)
    # key/value heads: the first HKV query-head programs also handle
    # KV head hq (GQA: Hq is a multiple of Hkv)
    if hq < HKV:
        kbase = b * N + HQ * D + hq * D
        kt = tl.load(qkv_ptr + kbase + offs, mask=dm, other=0.0).to(tl.float64)
        kt_p = tl.load(qkv_ptr + kbase + offs_p, mask=dm, other=0.0).to(tl.float64)
        ko = kt * c2 + sgn * kt_p * s2
        krow = ((b * HKV + hq) * SM + pos) * D
        tl.store(kc_ptr + krow + offs, ko.to(tl.float32), mask=dm)
        vt = tl.load(qkv_ptr + kbase + HKV * D + offs, mask=dm,
                     other=0.0).to(tl.float64)
        tl.store(vc_ptr + krow + offs, vt.to(tl.float32), mask=dm)


def solve(x, W_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out,
          B, d_model, H_q, H_kv, D, S_max):
    N = (H_q + 2 * H_kv) * D
    qkv = torch.empty(B, N, dtype=torch.float32, device=x.device)
    BLOCK_N = 128
    _qkv_kernel[(B,)](x, W_qkv, qkv, d_model, N, BLOCK_N, 32)
    _rope_scatter_kernel[(B, H_q)](qkv, cos_sin_cache, positions, Q_out,
                                   K_cache, V_cache, d_model, H_q, H_kv,
                                   D, N, S_max, 128)
