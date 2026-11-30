# Phase-2 spec: fused-layernorm-linear-gelu (LeetGPU #131, medium).
# Fused LN → linear+bias → exact erf GELU:
#   xhat = (x - mu)/sqrt(var + eps) * gamma + beta   (biased var)
#   h = xhat @ W + bias;  y = h/2 * (1 + erf(h/sqrt(2)))
# fp64 reference, tol 2e-3. Cases: the statement example
# (hand-checked), M=1, K=1, N=1, large common offset (−1000),
# gamma/beta non-identity, moderate perf-like shape.
import torch
import math


def _reference(x, W, gamma, beta, bias, eps, M, K, N):
    xd = x.double()
    mu = xd.mean(dim=1, keepdim=True)
    var = ((xd - mu) ** 2).mean(dim=1, keepdim=True)
    xhat = (xd - mu) / torch.sqrt(var + eps) * gamma.double() + beta.double()
    h = xhat @ W.double() + bias.double()
    return h * 0.5 * (1.0 + torch.erf(h / math.sqrt(2.0)))


def _case(x, W, gamma, beta, bias, y, eps, M, K, N):
    return (x, W, gamma, beta, bias, y, float(eps), M, K, N)


def cases():
    cases = []
    # statement example
    x = torch.tensor([[1., 3.], [2., 2.]], device="cuda")
    W = torch.tensor([[1., -1.], [0., 2.]], device="cuda")
    gamma = torch.ones(2, device="cuda")
    beta = torch.zeros(2, device="cuda")
    bias = torch.tensor([0., 1.], device="cuda")
    cases.append(_case(x, W, gamma, beta, bias,
                       torch.full((2, 2), 777.0, device="cuda"), 1e-5, 2, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(131)
    # M=1, K=1, N=1 edges
    for M, K, N in ((1, 8, 8), (8, 1, 8), (8, 8, 1)):
        x = torch.randn(M, K, device="cuda", generator=g) * 3
        W = torch.randn(K, N, device="cuda", generator=g)
        gamma = torch.rand(K, device="cuda", generator=g) * 2 + 0.5
        beta = torch.rand(K, device="cuda", generator=g) * 0.4 - 0.2
        bias = torch.rand(N, device="cuda", generator=g) * 0.4 - 0.2
        cases.append(_case(x, W, gamma, beta, bias,
                           torch.full((M, N), 777.0, device="cuda"),
                           1e-5, M, K, N))
    # large common offset (-1000)
    M, K, N = 8, 16, 16
    x = torch.randn(M, K, device="cuda", generator=g) * 2 - 1000.0
    W = torch.randn(K, N, device="cuda", generator=g)
    gamma = torch.rand(K, device="cuda", generator=g) * 2 + 0.5
    beta = torch.rand(K, device="cuda", generator=g) * 0.4 - 0.2
    bias = torch.rand(N, device="cuda", generator=g) * 0.4 - 0.2
    cases.append(_case(x, W, gamma, beta, bias,
                       torch.full((M, N), 777.0, device="cuda"), 1e-5, M, K, N))
    # moderate perf-like
    M, K, N = 32, 128, 128
    x = torch.randn(M, K, device="cuda", generator=g) * 4
    W = torch.randn(K, N, device="cuda", generator=g)
    gamma = torch.rand(K, device="cuda", generator=g) * 2 + 0.5
    beta = torch.rand(K, device="cuda", generator=g) * 0.4 - 0.2
    bias = torch.rand(N, device="cuda", generator=g) * 0.4 - 0.2
    cases.append(_case(x, W, gamma, beta, bias,
                       torch.full((M, N), 777.0, device="cuda"), 1e-5, M, K, N))
    return cases


def check(args):
    x, W, gamma, beta, bias, y, eps, M, K, N = args
    want = _reference(x, W, gamma, beta, bias, eps, M, K, N)
    got = y.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
