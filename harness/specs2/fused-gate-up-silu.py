# Phase-2 spec: fused-gate-up-silu (LeetGPU #146, hard).
# Fused gate-up projection + SiLU-mul epilogue:
#   g = x @ W_gate[:, :I]; u = x @ W_gate[:, I:]
#   output = SiLU(g) * u = g/(1+e^-g) * u
# fp32 I/O, fp64 reference, tol 2e-3. Cases: the statement example
# (hand-checked), M=1, H=1, I=1, large gate values (±20 → SiLU
# saturation), moderate perf-like shape.
import torch


def _reference(x, W, M, H, I):
    xd = x.double()
    Wd = W.double()
    g = xd @ Wd[:, :I]
    u = xd @ Wd[:, I:]
    return (g / (1.0 + torch.exp(-g))) * u


def _case(x, W, M, H, I):
    out = torch.full((M, I), 777.0, device="cuda")
    return (x, W, out, M, H, I)


def cases():
    cases = []
    # statement example
    x = torch.eye(2, device="cuda")
    W = torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]], device="cuda")
    cases.append(_case(x, W, 2, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(146)
    # M=1
    M, H, I = 1, 16, 8
    cases.append(_case(torch.randn(M, H, device="cuda", generator=g),
                       torch.randn(H, 2 * I, device="cuda", generator=g),
                       M, H, I))
    # H=1
    M, H, I = 4, 1, 8
    cases.append(_case(torch.randn(M, H, device="cuda", generator=g),
                       torch.randn(H, 2 * I, device="cuda", generator=g),
                       M, H, I))
    # I=1
    M, H, I = 4, 16, 1
    cases.append(_case(torch.randn(M, H, device="cuda", generator=g),
                       torch.randn(H, 2 * I, device="cuda", generator=g),
                       M, H, I))
    # large gate values (scaled to ±20: SiLU saturation path)
    M, H, I = 8, 64, 32
    x = torch.randn(M, H, device="cuda", generator=g)
    W = torch.randn(H, 2 * I, device="cuda", generator=g) * 5.0
    cases.append(_case(x, W, M, H, I))
    # moderate perf-like
    M, H, I = 32, 128, 256
    cases.append(_case(torch.randn(M, H, device="cuda", generator=g),
                       torch.randn(H, 2 * I, device="cuda", generator=g),
                       M, H, I))
    return cases


def check(args):
    x, W, out, M, H, I = args
    want = _reference(x, W, M, H, I)
    got = out.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
