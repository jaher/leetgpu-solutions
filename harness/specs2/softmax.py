# Phase-2 spec: softmax (LeetGPU #5).
# Global 1-D softmax: out = exp(x - max) / sum(exp(x - max)), atol=rtol=1e-5.
# Perf N=500k.
import torch


def cases():
    cases = []
    fixed = [
        [1.0, 2.0, 3.0],
        [0.0] * 16,
        [1e-6, 1e-7, 1e-8, 1e-9],
        [10.0, 15.0, 20.0],
        [5.0],
        [2.5] * 10,
        [1000.0, 1.0, 2.0, 3.0],
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        o = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, o, len(vals)))
    for n in [1023, 4096, 500_000]:
        x = torch.empty(n, device="cuda").uniform_(-10, 10)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((x, o, n))
    return cases


def check(args):
    x, o, n = args
    m = torch.max(x)
    ref = torch.exp(x - m) / torch.sum(torch.exp(x - m))
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
