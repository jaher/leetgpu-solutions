# Multi-Head Latent Attention decode (LeetGPU #114, hard) — Triton.
# Weight-absorbed MLA, three kernels (no per-head key materialization):
#   1. _qtil_kernel: q̃[h, r] = Σ_d q_nope[h, d]·W_UK[h, d, r] — one
#      program per head, fp64 scalar-d loop with a rank-wide vector
#      accumulator (W_UK (H, d, rank) rows stream contiguously).
#   2. _m_kernel: program per (head, 32-position chunk): chunk max of
#      the scores (q̃·c + q_pe·k_pe)·scale — stored to mb[h, chunk].
#   3. _latent_kernel: program per (head, rank-chunk of 64): folds the
#      chunk-row max into m, then per position recomputes the score,
#      w = e^{s−m}, accumulating z and latent[r] = Σ w·c[r]; finally
#      o[hd] is NOT here — the W_UV projection is a separate kernel.
#   4. _proj_kernel: program per (head, d-lane): o[h, d] = Σ_r
#      latent[h, r]·W_UV[h, r, d] (the big GEMM, fp64).
# fp32 I/O, fp64 accumulation (mirrors the CUDA reference at 1e-3).
import torch
import triton
import triton.language as tl


@triton.jit
def _qtil_kernel(q_ptr, wuk_ptr, qtil_ptr, rank, d, rope,
                 BLOCK_R: tl.constexpr):
    h = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R)
    rm = offs_r < rank
    acc = tl.zeros((BLOCK_R,), dtype=tl.float64)
    for dd in range(0, d):
        qv = tl.load(q_ptr + h * (d + rope) + dd).to(tl.float64)
        wv = tl.load(wuk_ptr + (h * d + dd) * rank + offs_r,
                     mask=rm, other=0.0).to(tl.float64)
        acc += qv * wv
    tl.store(qtil_ptr + h * rank + offs_r, acc, mask=rm)


@triton.jit
def _m_kernel(qtil_ptr, kv_ptr, q_ptr, mb_ptr, S, rank, rope, d,
              scale, BR: tl.constexpr):
    h = tl.program_id(0)
    ch = tl.program_id(1)
    offs_s = ch * 32 + tl.arange(0, 32)
    sm = offs_s < S
    offs_r = tl.arange(0, BR)
    rmask = offs_r < rank
    offs_o = tl.arange(0, 64)
    om = offs_o < rope
    qtil = tl.load(qtil_ptr + h * rank + offs_r, mask=rmask,
                   other=0.0).to(tl.float64)
    qpe = tl.load(q_ptr + h * (d + rope) + d + offs_o, mask=om,
                  other=0.0).to(tl.float64)
    c = tl.load(kv_ptr + offs_s[:, None] * (rank + rope) + offs_r[None, :],
                mask=sm[:, None] & rmask[None, :], other=0.0).to(tl.float64)
    kpe = tl.load(kv_ptr + offs_s[:, None] * (rank + rope) + rank + offs_o[None, :],
                  mask=sm[:, None] & om[None, :], other=0.0).to(tl.float64)
    s = (tl.sum(c * qtil[None, :], axis=1) +
         tl.sum(kpe * qpe[None, :], axis=1)) * scale
    s = tl.where(sm, s, -1e30)
    tl.store(mb_ptr + h * 128 + ch, tl.max(s, axis=0))


@triton.jit
def _latent_kernel(qtil_ptr, kv_ptr, q_ptr, mb_ptr, lat_ptr,
                   S, rank, rope, d, scale, BR: tl.constexpr):
    # program per (head, rank-chunk of 64): latent[r] = Σ w_t·c_t[r].
    # The SCORE dot needs the FULL qtil row (all rank lanes — the #96
    # chunked-projection lesson); only the latent accumulator is
    # chunk-local.
    h = tl.program_id(0)
    rc = tl.program_id(1)
    offs_r = rc * 64 + tl.arange(0, 64)
    rmask = offs_r < rank
    offs_o = tl.arange(0, 64)
    om = offs_o < rope
    offs_s = tl.arange(0, 32)
    offs_fr = tl.arange(0, BR)
    frmask = offs_fr < rank
    qtil_f = tl.load(qtil_ptr + h * rank + offs_fr, mask=frmask,
                     other=0.0).to(tl.float64)
    qpe = tl.load(q_ptr + h * (d + rope) + d + offs_o, mask=om,
                  other=0.0).to(tl.float64)
    # fold the chunk maxes into the head max (128 slots)
    m = tl.full((), -1e30, dtype=tl.float64)
    for ch in range(0, 128):
        mv = tl.load(mb_ptr + h * 128 + ch,
                     mask=ch < tl.cdiv(S, 32), other=-1e30).to(tl.float64)
        m = tl.maximum(m, mv)
    acc = tl.zeros((64,), dtype=tl.float64)
    z = tl.zeros((), dtype=tl.float64)
    for s0 in range(0, S, 32):
        sv = offs_s + s0
        sm = sv < S
        # full-rank c for the score dot...
        c_f = tl.load(kv_ptr + sv[:, None] * (rank + rope) + offs_fr[None, :],
                      mask=sm[:, None] & frmask[None, :], other=0.0).to(tl.float64)
        kpe = tl.load(kv_ptr + sv[:, None] * (rank + rope) + rank + offs_o[None, :],
                      mask=sm[:, None] & om[None, :], other=0.0).to(tl.float64)
        s = (tl.sum(c_f * qtil_f[None, :], axis=1) +
             tl.sum(kpe * qpe[None, :], axis=1)) * scale
        w = tl.exp(tl.where(sm, s - m, -1e30))
        z += tl.sum(w, axis=0)
        # ...chunk-local c for the latent accumulator
        c_loc = tl.load(kv_ptr + sv[:, None] * (rank + rope) + offs_r[None, :],
                        mask=sm[:, None] & rmask[None, :], other=0.0).to(tl.float64)
        acc += tl.sum(w[:, None] * c_loc, axis=0)
    tl.store(lat_ptr + h * rank + offs_r, (acc / z), mask=rmask)


@triton.jit
def _proj_kernel(lat_ptr, wuv_ptr, o_ptr, rank, d, BLOCK_R: tl.constexpr):
    h = tl.program_id(0)
    dd = tl.program_id(1)
    offs_r = tl.arange(0, BLOCK_R)
    rmask = offs_r < rank
    lat = tl.load(lat_ptr + h * rank + offs_r, mask=rmask,
                  other=0.0).to(tl.float64)
    # W_UV (H, rank, d): flat h*rank*d + r*d + dd
    wv = tl.load(wuv_ptr + (h * rank + offs_r) * d + dd, mask=rmask,
                 other=0.0).to(tl.float64)
    o = tl.sum(lat * wv, axis=0)
    tl.store(o_ptr + h * d + dd, o.to(tl.float32))


def solve(q, kv_cache, W_UK, W_UV, output, num_heads, seq_len,
          kv_lora_rank, head_dim, rope_dim):
    H, S, rank, d, rope = num_heads, seq_len, kv_lora_rank, head_dim, rope_dim
    scale = 1.0 / ((d + rope) ** 0.5)
    dev = q.device
    qtil = torch.empty(H, rank, dtype=torch.float64, device=dev)
    mb = torch.full((H, 128), -1e30, dtype=torch.float64, device=dev)
    lat = torch.empty(H, rank, dtype=torch.float64, device=dev)
    BLOCK_R = 512 if rank > 256 else (128 if rank > 64 else 64)
    _qtil_kernel[(H,)](q, W_UK, qtil, rank, d, rope, BLOCK_R)
    _m_kernel[(H, (S + 31) // 32)](qtil, kv_cache, q, mb, S, rank, rope,
                                   d, scale, BLOCK_R)
    _latent_kernel[(H, (rank + 63) // 64)](qtil, kv_cache, q, mb, lat,
                                           S, rank, rope, d, scale, BLOCK_R)
    _proj_kernel[(H, d)](lat, W_UV, output, rank, d, BLOCK_R)
