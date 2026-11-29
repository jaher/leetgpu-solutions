# Phase-2 spec: mean-squared-error (LeetGPU #27).
# mse[0] = mean((pred - target)^2); rtol=1e-4 (fp32 partial-sum order).
# Perf N=50M.
import torch


def cases():
    cases = []
    fixed = [
        ([1.0, 2.0, 3.0, 4.0], [1.5, 2.5, 3.5, 4.5]),
        ([5.0], [5.0]),
        ([0.0] * 16, [0.0] * 16),
        ([1e3, -1e3], [-1e3, 1e3]),
    ]
    for p, t in fixed:
        tp = torch.tensor(p, device="cuda")
        tt = torch.tensor(t, device="cuda")
        m = torch.full((1,), 777.0, device="cuda")
        cases.append((tp, tt, m, len(p)))
    for n in [1023, 4096, 50_000_000]:
        p = torch.empty(n, device="cuda").uniform_(-1000, 1000)
        t = torch.empty(n, device="cuda").uniform_(-1000, 1000)
        m = torch.full((1,), 777.0, device="cuda")
        cases.append((p, t, m, n))
    return cases


def check(args):
    p, t, m, n = args
    ref = torch.mean(torch.square(p - t))
    return torch.allclose(m, ref, atol=1e-5, rtol=1e-4)
