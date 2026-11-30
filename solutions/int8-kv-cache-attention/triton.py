# INT8 KV-Cache Attention (LeetGPU #96, medium) — Triton.
# Decode-phase MHA over an int8 KV cache, single query per head.
# Kernel 1 (_scores_kernel): one program per head, fp64 running max of
#   the dequant scores over s-tiles (K8[s]*k_scale[s] folded into the
#   dot; scale 1/sqrt(D)).
# Kernel 2 (_pv_kernel): one program per (head, d-chunk of 32). Second
#   pass over s recomputes the fp64 dequant dot, folds exp(score - m)
#   into both the denominator and the V-accumulator for its 32 output
#   columns (V8[s,:]*v_scale[s]); final divide by z. Score recompute
#   per pass keeps everything in registers — no score buffer, no
#   atomics.
# fp32 I/O, fp64 accumulation (mirrors the CUDA reference at 1e-3).
import torch
import triton
import triton.language as tl


@triton.jit
def _scores_kernel(q_ptr, k8_ptr, ks_ptr, m_ptr, S, D,
                   scale, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr):
    h = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    dm = offs_d < D
    q = tl.load(q_ptr + h * D + offs_d, mask=dm, other=0.0).to(tl.float32)
    offs_s = tl.arange(0, BLOCK_S)
    NEG30 = tl.full((), -1e30, tl.float32)
    m_i = tl.full((BLOCK_S,), -1e30, dtype=tl.float32)
    for s0 in range(0, S, BLOCK_S):
        sv = offs_s + s0
        sm = sv < S
        kptr = k8_ptr + h * S * D + sv[:, None] * D + offs_d[None, :]
        k8 = tl.load(kptr, mask=sm[:, None] & dm[None, :],
                     other=0).to(tl.float32)
        ks = tl.load(ks_ptr + h * S + sv, mask=sm, other=0.0).to(tl.float32)
        acc = tl.sum(k8 * ks[:, None] * q[None, :], axis=1)  # (BLOCK_S,)
        m_i = tl.maximum(m_i, tl.where(sm, acc * scale, NEG30))
    tl.store(m_ptr + h, tl.max(m_i, axis=0))


@triton.jit
def _pv_kernel(q_ptr, k8_ptr, ks_ptr, v8_ptr, vs_ptr, m_ptr, o_ptr,
               S, D, scale, BLOCK_S: tl.constexpr, BLOCK_D: tl.constexpr,
               BLOCK_FD: tl.constexpr):
    h = tl.program_id(0)
    doff = tl.program_id(1) * BLOCK_D
    offs_d = doff + tl.arange(0, BLOCK_D)
    dm = offs_d < D
    offs_s = tl.arange(0, BLOCK_S)
    # full-D lane range for the SCORE dot (identical in every chunk —
    # scores depend on all D query/key columns, only the V-accumulator
    # is chunk-local)
    offs_fd = tl.arange(0, BLOCK_FD)
    fm = offs_fd < D
    qf = tl.load(q_ptr + h * D + offs_fd, mask=fm, other=0.0).to(tl.float32)
    NEG30 = tl.full((), -1e30, tl.float32)
    m = tl.load(m_ptr + h)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    z = tl.zeros((), dtype=tl.float32)
    for s0 in range(0, S, BLOCK_S):
        sv = offs_s + s0
        sm = sv < S
        kfptr = k8_ptr + h * S * D + sv[:, None] * D + offs_fd[None, :]
        kf = tl.load(kfptr, mask=sm[:, None] & fm[None, :],
                     other=0).to(tl.float32)
        ks = tl.load(ks_ptr + h * S + sv, mask=sm, other=0.0).to(tl.float32)
        scores = tl.sum(kf * ks[:, None] * qf[None, :], axis=1) * scale
        w = tl.exp(tl.where(sm, scores - m, NEG30))  # (BLOCK_S,)
        z += tl.sum(w, axis=0)
        # chunk-local V columns
        vptr = v8_ptr + h * S * D + sv[:, None] * D + offs_d[None, :]
        v8 = tl.load(vptr, mask=sm[:, None] & dm[None, :],
                     other=0).to(tl.float32)
        vs = tl.load(vs_ptr + h * S + sv, mask=sm, other=0.0).to(tl.float32)
        acc += tl.sum(w[:, None] * (v8 * vs[:, None]), axis=0)
    o = acc / z
    tl.store(o_ptr + h * D + offs_d, o.to(tl.float32), mask=dm)


def solve(Q, K_int8, V_int8, k_scale, v_scale, output, num_heads,
          seq_len, head_dim):
    H, S, D = num_heads, seq_len, head_dim
    m_buf = torch.empty(H, dtype=torch.float32, device=Q.device)
    BLOCK_S, BLOCK_D = 128, 32
    scale = 1.0 / (D ** 0.5)
    _scores_kernel[(H,)](Q, K_int8, k_scale, m_buf, S, D, scale,
                         BLOCK_S, BLOCK_D)
    _pv_kernel[(H, (D + BLOCK_D - 1) // BLOCK_D)](Q, K_int8, k_scale, V_int8, v_scale,
                                  m_buf, output, S, D, scale,
                                  BLOCK_S, BLOCK_D, 256)
