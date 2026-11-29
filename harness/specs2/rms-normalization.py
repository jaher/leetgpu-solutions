# Phase-2 spec: rms-normalization (LeetGPU #50).
# GLOBAL 1-D RMSNorm: rms = sqrt(mean(x^2) + eps); out = gamma*x/rms + beta.
# atol=rtol=1e-5. Perf N=100k.
import torch


def cases():
    cases = []
    fixed = [
        ([1.0, 2.0, 3.0, 4.0], 1.0, 0.0, 1e-5),
        ([5.0], 1.0, 0.0, 1e-5),
        ([0.0] * 16, 2.0, 0.5, 1e-5),
        ([1e3, -1e3, 1e-3, -1e-3], 1.5, 0.0, 1e-5),
    ]
    for vals, g, b, eps in fixed:
        x = torch.tensor(vals, device="cuda")
        o = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, g, b, o, len(vals), eps))
    for n in [1023, 4096, 100_000]:
        x = torch.empty(n, device="cuda").uniform_(-10, 10)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((x, 1.5, 0.0, o, n, 1e-5))
    return cases


def check(args):
    x, g, b, o, n, eps = args
    rms = torch.sqrt(torch.mean(x ** 2) + eps)
    ref = g * (x / rms) + b
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
