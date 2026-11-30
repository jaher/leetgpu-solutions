# Fused AdamW (LeetGPU #127, medium) — Triton.
# Single fused elementwise step, one program covers BLOCK elements:
# decoupled weight decay on the pre-update params, moment updates,
# bias-corrected adaptive step — all in one pass, all in fp64, stores
# back to params/m/v in place.
import torch
import triton
import triton.language as tl


@triton.jit
def _adamw_kernel(p_ptr, g_ptr, m_ptr, v_ptr, N, lr, b1, b2, eps, wd, t,
                  pow1, pow2, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    p = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float64)
    p = p * (1.0 - lr * wd)
    m = b1 * m + (1.0 - b1) * g
    v = b2 * v + (1.0 - b2) * g * g
    m_hat = m / pow1
    v_hat = v / pow2
    p = p - lr * m_hat / (tl.sqrt(v_hat) + eps)
    tl.store(p_ptr + offs, p.to(tl.float32), mask=mask)
    tl.store(m_ptr + offs, m.to(tl.float32), mask=mask)
    tl.store(v_ptr + offs, v.to(tl.float32), mask=mask)


def solve(params, grad, m, v, lr, beta1, beta2, eps, weight_decay, t, N):
    BLOCK = 1024
    pow1 = 1.0 - beta1 ** t
    pow2 = 1.0 - beta2 ** t
    _adamw_kernel[((N + BLOCK - 1) // BLOCK,)](
        params, grad, m, v, N, float(lr), float(beta1), float(beta2),
        float(eps), float(weight_decay), t, pow1, pow2, BLOCK)
