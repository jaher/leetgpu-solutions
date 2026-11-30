# Phase-2 spec: differential-attention (LeetGPU #148, hard).
# Causal differential attention: per head, two softmax maps from the
# two halves of Q/K; O[i] = Σ_{t<=i} (A1 - λh·A2) V[t, h];
# output[i,h] = (1 - lambda_init) · O / sqrt(mean(O² over 2d) + 1e-5).
# All-zero O rows → all-zero output (the RMS denominator is 1e-5-ish
# so 0/1e-5·0 = 0... actually the formula gives 0/sqrt(1e-5) = 0 ✓).
# fp64 reference, tol 2e-3. Cases: the statement example
# (hand-checked), S=1, h=d (1-wide halves), lambda=0, lambda=1,
# all-zero O (Q2 == Q1 and K halved such that A1 == λ A2... simpler:
# V = 0), moderate perf-like shape.
import torch


def _reference(Q, K, V, lambdas, S, H, d, lambda_init):
    Qd = Q.double().view(S, H, 2 * d)
    Kd = K.double().view(S, H, 2 * d)
    Vd = V.double().view(S, H, 2 * d)
    out = torch.zeros(S, H, 2 * d, dtype=torch.float64, device=Q.device)
    for h in range(H):
        lam = lambdas[h].double()
        q1 = Qd[:, h, :d]
        q2 = Qd[:, h, d:]
        k1 = Kd[:, h, :d]
        k2 = Kd[:, h, d:]
        v = Vd[:, h]
        for i in range(S):
            s1 = (k1[:i + 1] @ q1[i]) / (d ** 0.5)
            s2 = (k2[:i + 1] @ q2[i]) / (d ** 0.5)
            a1 = torch.softmax(s1, dim=0)
            a2 = torch.softmax(s2, dim=0)
            o = ((a1 - lam * a2)[:, None] * v[:i + 1]).sum(dim=0)
            rms = torch.sqrt((o * o).mean() + 1e-5)
            out[i, h] = (1.0 - lambda_init) * o / rms
    return out


def _case(Q, K, V, lambdas, out, S, H, d, lambda_init):
    return (Q, K, V, lambdas, out, S, H, d, float(lambda_init))


def cases():
    cases = []
    # statement example
    # (S, H, 2d), d=1: Q rows [1,0]/[1,0], K rows [0,5]/[1,7],
    # V rows [2,0]/[0,2]
    Q = torch.tensor([[[1., 0.]], [[1., 0.]]], device="cuda")
    K = torch.tensor([[[0., 5.]], [[1., 7.]]], device="cuda")
    V = torch.tensor([[[2., 0.]], [[0., 2.]]], device="cuda")
    lambdas = torch.tensor([0.5], device="cuda")
    cases.append(_case(Q, K, V, lambdas,
                       torch.full((2, 1, 2), 777.0, device="cuda"),
                       2, 1, 1, 0.2))
    g = torch.Generator(device="cuda").manual_seed(148)
    # S=1
    S, H, d = 1, 2, 4
    cases.append(_case(torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.rand(H, device="cuda", generator=g) * 2 - 1,
                       torch.full((S, H, 2*d), 777.0, device="cuda"),
                       S, H, d, 0.2))
    # lambda = 0 (single-map path)
    S, H, d = 8, 2, 8
    cases.append(_case(torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.zeros(H, device="cuda"),
                       torch.full((S, H, 2*d), 777.0, device="cuda"),
                       S, H, d, 0.2))
    # lambda = 1
    cases.append(_case(torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.ones(H, device="cuda"),
                       torch.full((S, H, 2*d), 777.0, device="cuda"),
                       S, H, d, 0.2))
    # V = 0 → all-zero O → output 0
    cases.append(_case(torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.zeros(S, H, 2*d, device="cuda"),
                       torch.rand(H, device="cuda", generator=g) * 2 - 1,
                       torch.full((S, H, 2*d), 777.0, device="cuda"),
                       S, H, d, 0.2))
    # moderate perf-like
    S, H, d = 64, 4, 16
    cases.append(_case(torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.randn(S, H, 2*d, device="cuda", generator=g),
                       torch.rand(H, device="cuda", generator=g) * 2 - 1,
                       torch.full((S, H, 2*d), 777.0, device="cuda"),
                       S, H, d, 0.1))
    return cases


def check(args):
    Q, K, V, lambdas, out, S, H, d, lambda_init = args
    want = _reference(Q, K, V, lambdas, S, H, d, lambda_init)
    got = out.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
