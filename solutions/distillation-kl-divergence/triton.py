# Distillation KL Divergence (LeetGPU #150, medium) — Triton.
# One program per row, two passes over the V lane (fp64, stable):
#   pass 1: row max of a and b (shift for the exp)
#   pass 2: LSE_a = m_a + log Σ exp(a − m_a), same for b, and
#           kl = Σ p(a − b) + LSE_b − LSE_a
#   (algebraically = Σ p(log p − log q); the shift makes exp safe for
#    logits in ±500/T.)
# V handled in 1024-lane tiles; p recomputed per tile from the final
# LSEs. fp32 I/O, fp64 accumulation.
import torch
import triton
import triton.language as tl


@triton.jit
def _kl_kernel(t_ptr, s_ptr, o_ptr, V, T,
               BLOCK_V: tl.constexpr):
    i = tl.program_id(0)
    offs = tl.arange(0, BLOCK_V)
    m_a = tl.full((), -1e30, dtype=tl.float32)
    m_b = tl.full((), -1e30, dtype=tl.float32)
    for v0 in range(0, V, BLOCK_V):
        vv = offs + v0
        vm = vv < V
        av = tl.load(t_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        bv = tl.load(s_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        m_a = tl.maximum(m_a, tl.max(av, axis=0))
        m_b = tl.maximum(m_b, tl.max(bv, axis=0))
    za = tl.zeros((), dtype=tl.float32)
    zb = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BLOCK_V):
        vv = offs + v0
        vm = vv < V
        av = tl.load(t_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        bv = tl.load(s_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        za += tl.sum(tl.exp(av - m_a), axis=0)
        zb += tl.sum(tl.exp(bv - m_b), axis=0)
    lse_a = m_a + tl.log(za)
    lse_b = m_b + tl.log(zb)
    kl = tl.zeros((), dtype=tl.float32)
    for v0 in range(0, V, BLOCK_V):
        vv = offs + v0
        vm = vv < V
        av = tl.load(t_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        bv = tl.load(s_ptr + i * V + vv, mask=vm, other=-1e30).to(tl.float32) / T
        log_p = av - lse_a
        p = tl.exp(log_p)
        kl += tl.sum(p * (av - bv), axis=0)
    kl += lse_b - lse_a
    tl.store(o_ptr + i, kl.to(tl.float32))


def solve(teacher_logits, student_logits, kl, temperature, N, V):
    _kl_kernel[(N,)](teacher_logits, student_logits, kl, V,
                     float(temperature), 1024)
