# Fused AdamW (LeetGPU #127, medium) — PyTorch.
# Single AdamW step in place: decoupled weight decay first (pre-update
# value), then moment updates, bias correction, adaptive step.
# fp64 chain, fp32 I/O.
import torch


def solve(params, grad, m, v, lr, beta1, beta2, eps, weight_decay, t, N):
    p = params.double()
    g = grad.double()
    md = m.double()
    vd = v.double()
    p *= (1.0 - lr * weight_decay)
    md.mul_(beta1).add_((1.0 - beta1) * g)
    vd.mul_(beta2).add_((1.0 - beta2) * g * g)
    m_hat = md / (1.0 - beta1 ** t)
    v_hat = vd / (1.0 - beta2 ** t)
    p -= lr * m_hat / (v_hat.sqrt() + eps)
    params.copy_(p.float())
    m.copy_(md.float())
    v.copy_(vd.float())
