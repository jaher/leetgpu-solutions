# Phase-2 spec: kimi-delta-attention (LeetGPU #120, medium).
# Kimi Delta Attention: per batch, S_0 = 0 (d x d);
#   S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
#   o_t = S_t^T q_t
# Q/K/V/alpha (B, T, d); beta (B, T). fp64 reference, tol 1e-3.
# Cases: the statement example (hand-checked), B=1 T=1, d=1, alpha=1
# (plain delta rule), beta=0 (pure decay, output 0), moderate
# perf-like shape.
import torch


def _reference(Q, K, V, alpha, beta, B, T, d):
    out = torch.zeros(B, T, d, dtype=torch.float64, device=Q.device)
    for b in range(B):
        S = torch.zeros(d, d, dtype=torch.float64, device=Q.device)
        for t in range(T):
            a = alpha[b, t].double()                       # (d,)
            bt = beta[b, t].double()
            k = K[b, t].double()
            v = V[b, t].double()
            # S = (I - beta k k^T) Diag(alpha) S + beta k v^T — Diag
            # scales the ROWS of S (left multiply); the delta term is
            # (I - beta k k^T) applied from the left
            Sd = S * a[:, None]
            S = Sd - (bt * k[:, None]) @ (k[None, :] @ Sd) + \
                (bt * k[:, None]) @ v[None, :]
            out[b, t] = S.t() @ Q[b, t].double()
    return out


def _case(Q, K, V, alpha, beta, B, T, d):
    out = torch.full((B, T, d), 777.0, device="cuda")
    return (Q, K, V, alpha, beta, out, B, T, d)


def _norm_k(k):
    n = k.norm(dim=-1, keepdim=True)
    return torch.where(n > 0, k / n.clamp(min=1e-12), k)


def cases():
    cases = []
    # statement example
    Q = torch.tensor([[[1., 0.], [1., 1.]]], device="cuda")
    K = torch.tensor([[[1., 0.], [0., 1.]]], device="cuda")
    V = torch.tensor([[[1., 2.], [2., 0.]]], device="cuda")
    alpha = torch.tensor([[[1., 1.], [0.5, 0.5]]], device="cuda")
    beta = torch.tensor([[1., 0.5]], device="cuda")
    cases.append(_case(Q, K, V, alpha, beta, 1, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(120)
    # B=1 T=1
    B, T, d = 1, 1, 8
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       _norm_k(K0), torch.randn(B, T, d, device="cuda", generator=g),
                       torch.rand(B, T, d, device="cuda", generator=g) * 0.5 + 0.5,
                       torch.rand(B, T, device="cuda", generator=g),
                       B, T, d))
    # d=1
    B, T, d = 2, 16, 1
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       _norm_k(K0), torch.randn(B, T, d, device="cuda", generator=g),
                       torch.rand(B, T, d, device="cuda", generator=g) * 0.5 + 0.5,
                       torch.rand(B, T, device="cuda", generator=g),
                       B, T, d))
    # alpha = 1 everywhere: plain delta rule
    B, T, d = 2, 32, 16
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       _norm_k(K0), torch.randn(B, T, d, device="cuda", generator=g),
                       torch.ones(B, T, d, device="cuda"),
                       torch.rand(B, T, device="cuda", generator=g),
                       B, T, d))
    # beta = 0: state stays 0, output 0
    B, T, d = 1, 8, 8
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       _norm_k(K0), torch.randn(B, T, d, device="cuda", generator=g),
                       torch.rand(B, T, d, device="cuda", generator=g) * 0.5 + 0.5,
                       torch.zeros(B, T, device="cuda"),
                       B, T, d))
    # zero K rows (allowed: k_t = 0)
    B, T, d = 1, 12, 8
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    Kn = _norm_k(K0)
    Kn[:, ::3, :] = 0.0
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       Kn, torch.randn(B, T, d, device="cuda", generator=g),
                       torch.rand(B, T, d, device="cuda", generator=g) * 0.5 + 0.5,
                       torch.rand(B, T, device="cuda", generator=g),
                       B, T, d))
    # moderate perf-like
    B, T, d = 4, 256, 64
    K0 = torch.randn(B, T, d, device="cuda", generator=g)
    cases.append(_case(torch.randn(B, T, d, device="cuda", generator=g),
                       _norm_k(K0), torch.randn(B, T, d, device="cuda", generator=g),
                       torch.rand(B, T, d, device="cuda", generator=g) * 0.5 + 0.5,
                       torch.rand(B, T, device="cuda", generator=g),
                       B, T, d))
    return cases


def check(args):
    Q, K, V, alpha, beta, out, B, T, d = args
    want = _reference(Q, K, V, alpha, beta, B, T, d)

    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any()
    return bool(ok)
