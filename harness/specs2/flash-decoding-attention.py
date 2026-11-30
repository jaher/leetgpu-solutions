# Phase-2 spec: flash-decoding-attention (LeetGPU #141, hard).
# Long-context decode SDPA: s = Q·K/sqrt(D) over the full cache,
# softmax (stable), output = softmax @ V. T << S. fp64 reference,
# tol 1e-3. Cases: the statement example (hand-checked), T=1 S=1,
# D=256 max, T=16, S large-ish (moderate), random.
import torch


def _reference(Q, K, V, T, S, H, D):
    Qd = Q.double().view(T, H, D)
    Kd = K.double().view(S, H, D)
    Vd = V.double().view(S, H, D)
    out = torch.zeros(T, H, D, dtype=torch.float64, device=Q.device)
    sc = torch.einsum("thd,shd->ths", Qd, Kd) / (D ** 0.5)
    w = torch.softmax(sc, dim=2)
    return torch.einsum("ths,shd->thd", w, Vd)


def _case(Q, K, V, out, T, S, H, D):
    return (Q, K, V, out, T, S, H, D)


def cases():
    cases = []
    # statement example
    Q = torch.tensor([1., 0., 0., 1.], device="cuda").view(2, 1, 2)
    K = torch.tensor([1., 0., 0., 1., 1., 1.], device="cuda").view(3, 1, 2)
    V = torch.tensor([1., 2., 3., 4., 5., 6.], device="cuda").view(3, 1, 2)
    cases.append(_case(Q, K, V, torch.full((2, 1, 2), 777.0, device="cuda"),
                       2, 3, 1, 2))
    g = torch.Generator(device="cuda").manual_seed(141)
    # T=1, S=1
    T, S, H, D = 1, 1, 2, 8
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, S, H, D))
    # D=256 max
    T, S, H, D = 2, 64, 4, 256
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, S, H, D))
    # T=16
    T, S, H, D = 16, 128, 8, 64
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, S, H, D))
    # large scores
    T, S, H, D = 2, 256, 4, 64
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g) * 5,
                       torch.randn(S, H, D, device="cuda", generator=g) * 5,
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, S, H, D))
    # moderate
    T, S, H, D = 4, 512, 8, 128
    cases.append(_case(torch.randn(T, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.randn(S, H, D, device="cuda", generator=g),
                       torch.full((T, H, D), 777.0, device="cuda"),
                       T, S, H, D))
    return cases


def check(args):
    Q, K, V, out, T, S, H, D = args
    want = _reference(Q, K, V, T, S, H, D)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
