# Phase-2 spec: batch-normalization (LeetGPU #40).
# Per-channel batchnorm over (N, C): biased variance, eps inside sqrt,
# out = gamma * (x - mean)/sqrt(var + eps) + beta. Reference fp64
# (mirrors the harness loop). atol=rtol=1e-4. Perf N=5000, C=512.
import torch


def cases():
    cases = []
    for n, c in [(1, 1), (4, 3), (100, 16), (5000, 512)]:
        x = torch.empty(n, c, device="cuda").uniform_(-10, 10)
        g = torch.empty(c, device="cuda").uniform_(0.5, 2.0)
        b = torch.empty(c, device="cuda").uniform_(-2, 2)
        o = torch.full((n, c), 777.0, device="cuda")
        cases.append((x, g, b, o, n, c, 1e-5))
    return cases


def check(args):
    x, g, b, o, n, c, eps = args
    xd = x.double()
    mean = xd.mean(dim=0)
    var = ((xd - mean) ** 2).sum(dim=0) / n  # biased
    ref = (g.double() * (xd - mean) / torch.sqrt(var + eps) + b.double())
    return torch.allclose(o, ref.float(), atol=1e-4, rtol=1e-4)
