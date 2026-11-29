# Phase-2 spec: silu (LeetGPU #52).
# output = input * sigmoid(input), atol=rtol=1e-5. Perf N=50k (tiny).
import torch


def cases():
    cases = []
    fixed = [
        [0.5, 1.0, -0.5],
        [1.0, 2.0, 3.0, 4.0],
        [0.0, -0.0],
        [-20.0, 20.0, -50.0, 50.0],
        [1e-6, -1e-6],
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        y = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, y, len(vals)))
    for n in [1023, 4096, 50_000]:
        x = torch.empty(n, device="cuda").uniform_(-50, 50)
        y = torch.full((n,), 777.0, device="cuda")
        cases.append((x, y, n))
    return cases


def check(args):
    x, y, n = args
    return torch.allclose(y, x * torch.sigmoid(x), atol=1e-5, rtol=1e-5)
