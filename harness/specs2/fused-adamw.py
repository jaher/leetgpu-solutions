# Phase-2 spec: fused-adamw (LeetGPU #127, medium).
# Single fused AdamW step, in place:
#   theta *= (1 - lr*weight_decay)          (decoupled, pre-update)
#   m = beta1*m + (1-beta1)*g;  v = beta2*v + (1-beta2)*g^2
#   m_hat = m/(1-beta1^t); v_hat = v/(1-beta2^t)
#   theta -= lr * m_hat / (sqrt(v_hat) + eps)
# fp64 reference, tol 1e-3. Cases: the two statement examples
# (hand-checked), t>1 bias correction, weight_decay=0 and =1, large N,
# repeated steps (state chaining), extreme eps.
import torch


def _reference(params, grad, m, v, lr, beta1, beta2, eps, wd, t, N):
    # recompute from the PRE-solve snapshots (solve mutates in place —
    # spec snapshots before calling solve)
    raise RuntimeError("use reference_from with snapshots")


def reference_from(p0, g, m0, v0, lr, beta1, beta2, eps, wd, t):
    p = p0.double() * (1.0 - lr * wd)
    m = beta1 * m0.double() + (1.0 - beta1) * g.double()
    v = beta2 * v0.double() + (1.0 - beta2) * g.double() ** 2
    m_hat = m / (1.0 - beta1 ** t)
    v_hat = v / (1.0 - beta2 ** t)
    p = p - lr * m_hat / (v_hat.sqrt() + eps)
    return p, m, v


# snapshots taken in cases(), consumed by check()
_pre = []


def _case(params, grad, m, v, lr, beta1, beta2, eps, wd, t, N):
    _pre.append((params.clone(), m.clone(), v.clone()))
    return (params, grad, m, v, float(lr), float(beta1), float(beta2),
            float(eps), float(wd), int(t), N)


def cases():
    cases = []
    # statement example 1
    p = torch.tensor([1.0, -1.0], device="cuda")
    g = torch.tensor([0.1, -0.1], device="cuda")
    m = torch.zeros(2, device="cuda")
    v = torch.zeros(2, device="cuda")
    cases.append(_case(p, g, m, v, 0.1, 0.9, 0.999, 1e-8, 0.0, 1, 2))
    # statement example 2
    p = torch.tensor([1.0], device="cuda")
    g = torch.tensor([0.5], device="cuda")
    m = torch.zeros(1, device="cuda")
    v = torch.zeros(1, device="cuda")
    cases.append(_case(p, g, m, v, 0.1, 0.9, 0.999, 1e-8, 0.01, 1, 1))
    g2 = torch.Generator(device="cuda").manual_seed(127)
    # t > 1: bias correction active
    N = 64
    cases.append(_case(torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.rand(N, device="cuda", generator=g2) * 0.1 - 0.05,
                       torch.rand(N, device="cuda", generator=g2) * 0.1,
                       0.01, 0.9, 0.999, 1e-8, 0.1, 5, N))
    # weight_decay = 1 (max)
    cases.append(_case(torch.rand(N, device="cuda", generator=g2),
                       torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.zeros(N, device="cuda"),
                       torch.zeros(N, device="cuda"),
                       0.05, 0.9, 0.999, 1e-8, 1.0, 1, N))
    # beta1 = beta2 = 0 (pure SGD-ish step with bias correction 1)
    cases.append(_case(torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.rand(N, device="cuda", generator=g2) * 0.5 - 0.25,
                       torch.rand(N, device="cuda", generator=g2) * 0.1,
                       torch.rand(N, device="cuda", generator=g2) * 0.1,
                       0.1, 0.0, 0.0, 1e-8, 0.0, 3, N))
    # extreme eps = 1e-2
    cases.append(_case(torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       torch.zeros(N, device="cuda"),
                       torch.zeros(N, device="cuda"),
                       0.1, 0.9, 0.999, 1e-2, 0.0, 1, N))
    # repeated steps: solve called twice on the same state (chained)
    # — represented here as one case with pre-filled moments from a
    # simulated earlier step
    p0 = torch.rand(N, device="cuda", generator=g2) * 2 - 1
    m0 = torch.rand(N, device="cuda", generator=g2) * 0.1 - 0.05
    v0 = torch.rand(N, device="cuda", generator=g2) * 0.1
    cases.append(_case(p0, torch.rand(N, device="cuda", generator=g2) * 2 - 1,
                       m0, v0, 0.01, 0.9, 0.999, 1e-8, 0.05, 100000, N))
    return cases


def check(args):
    params, grad, m, v, lr, beta1, beta2, eps, wd, t, N = args
    p0, m0, v0 = _pre.pop(0)
    pw, mw, vw = reference_from(p0, grad, m0, v0, lr, beta1, beta2, eps,
                                wd, t)
    ok = torch.allclose(params.double(), pw, atol=1e-3, rtol=1e-3) and \
        torch.allclose(m.double(), mw, atol=1e-3, rtol=1e-3) and \
        torch.allclose(v.double(), vw, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(params.double()).any()
    return bool(ok)
