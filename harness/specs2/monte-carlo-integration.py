# Phase-2 spec: monte-carlo-integration (LeetGPU #35).
# result = (b-a) * mean(y_samples); samples pre-drawn. The reference sums
# in fp64 then scales (mirrors the harness). tol 0.01 + 0.01*|ref|.
# Perf N=10M, y in [-1000,1000), a=-10, b=10.
import torch


def cases():
    cases = []
    specs = [
        (1, 0.0, 1.0, 0.0, 1.0),
        (4, -10.0, 10.0, -1.0, 1.0),
        (1000, 0.0, 2.0, -5.0, 5.0),
        (10_000_000, -10.0, 10.0, -1000.0, 1000.0),
    ]
    for n, a, b, lo, hi in specs:
        y = torch.empty(n, device="cuda").uniform_(lo, hi)
        r = torch.zeros(1, device="cuda")
        cases.append((y, r, a, b, n))
    return cases


def check(args):
    y, r, a, b, n = args
    ref = (b - a) * y.double().sum().item() / n
    tol = 0.01 + 0.01 * abs(ref)
    return abs(r.item() - ref) <= tol
