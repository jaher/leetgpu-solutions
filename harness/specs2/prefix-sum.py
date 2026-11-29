# Phase-2 spec: prefix-sum (LeetGPU #16).
# output = inclusive cumsum of input; atol=rtol=0.01 (fp32 running sums
# over 250k terms drift — the loose tolerance is deliberate). Perf N=250k.
import torch


def cases():
    cases = []
    fixed = [
        [1.0, 2.0, 3.0, 4.0],
        [42.0],
        [0.0] * 16,
        [-1.0, 1.0] * 50,
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        o = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, o, len(vals)))
    for n in [1023, 4096, 250_000]:
        x = torch.empty(n, device="cuda").uniform_(-100, 100)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((x, o, n))
    return cases


def check(args):
    x, o, n = args
    return torch.allclose(o, torch.cumsum(x, dim=0), atol=0.01, rtol=0.01)
