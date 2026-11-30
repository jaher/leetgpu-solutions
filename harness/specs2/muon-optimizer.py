# Phase-2 spec: muon-optimizer (LeetGPU #151, medium).
# One Muon update direction: V = momentum*Buf + G; X0 = V/(||V||F+1e-7);
# 5 Newton-Schulz steps with a=3.4445, b=-4.7750, c=2.0315:
#   A = X X^T; B = b A + c A^2; X = a X + B X
# (transposed when M > N so the Gram is on the smaller dim — the
# spec allows it; the reference runs the literal form on (M, N)).
# output = X * sqrt(max(M, N)). fp32 matmuls at fp64 accumulate
# (reference in fp64; tol 2e-3 — the iteration is fp32-sensitive at
# ~1e-3 relative).
import math
import torch


def _reference(G, Buf, M, N, momentum):
    V = momentum * Buf.double() + G.double()
    X = V / (V.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    Xt = X.t() if M > N else X
    for _ in range(5):
        A = Xt @ Xt.t()
        B = b * A + c * (A @ A)
        Xt = a * Xt + B @ Xt
    X = Xt.t() if M > N else Xt
    return X * math.sqrt(max(M, N))


def _case(G, Buf, out, M, N, momentum):
    return (G, Buf, out, M, N, float(momentum))


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(151)
    # statement example
    G = torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]], device="cuda")
    Buf = torch.tensor([[0.1, 0.2, 0.0], [-0.3, 0.4, 0.1]], device="cuda")
    cases.append(_case(G, Buf, torch.full((2, 3), 777.0, device="cuda"),
                       2, 3, 0.9))
    # momentum = 0
    cases.append(_case(G, Buf, torch.full((2, 3), 777.0, device="cuda"),
                       2, 3, 0.0))
    # square small
    G = torch.randn(4, 4, device="cuda", generator=g)
    Buf = torch.randn(4, 4, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((4, 4), 777.0, device="cuda"),
                       4, 4, 0.5))
    # tall (M > N): transposed path
    G = torch.randn(8, 3, device="cuda", generator=g)
    Buf = torch.randn(8, 3, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((8, 3), 777.0, device="cuda"),
                       8, 3, 0.9))
    # wide (N > M): literal path
    G = torch.randn(3, 8, device="cuda", generator=g)
    Buf = torch.randn(3, 8, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((3, 8), 777.0, device="cuda"),
                       3, 8, 0.9))
    # 1-row / 1-col
    G = torch.randn(1, 6, device="cuda", generator=g)
    Buf = torch.randn(1, 6, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((1, 6), 777.0, device="cuda"),
                       1, 6, 0.5))
    G = torch.randn(6, 1, device="cuda", generator=g)
    Buf = torch.randn(6, 1, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((6, 1), 777.0, device="cuda"),
                       6, 1, 0.5))
    # moderate
    G = torch.randn(64, 48, device="cuda", generator=g)
    Buf = torch.randn(64, 48, device="cuda", generator=g)
    cases.append(_case(G, Buf, torch.full((64, 48), 777.0, device="cuda"),
                       64, 48, 0.95))
    return cases


def check(args):
    G, Buf, out, M, N, momentum = args
    want = _reference(G, Buf, M, N, momentum)
    got = out.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
