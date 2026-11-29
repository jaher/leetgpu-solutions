# Phase-2 spec: value-clipping (LeetGPU #62).
# output = clamp(input, lo, hi), atol=rtol=1e-5. Perf N=100k.
import torch


def cases():
    cases = []
    fixed = [
        ([1.5, -2.0, 3.0, 4.5], 0.0, 3.5),
        ([-1.0, 2.0, 5.0], -0.5, 2.5),
        ([0.0, 0.0], -1.0, 1.0),
        ([10.0, -10.0], 10.0, 10.0),  # lo == hi
        ([1e6, -1e6, 0.5], -100.0, 100.0),
    ]
    for vals, lo, hi in fixed:
        x = torch.tensor(vals, device="cuda")
        y = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, y, lo, hi, len(vals)))
    for n in [1023, 4096, 100_000]:
        x = torch.empty(n, device="cuda").uniform_(-100, 100)
        y = torch.full((n,), 777.0, device="cuda")
        cases.append((x, y, -51.24, 39.51, n))
    return cases


def check(args):
    x, y, lo, hi, n = args
    return torch.allclose(y, x.clamp(min=lo, max=hi), atol=1e-5, rtol=1e-5)
