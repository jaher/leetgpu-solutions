# Phase-2 spec: sigmoid (LeetGPU #68).
# Y = sigmoid(X), atol=rtol=1e-5. Perf N=50M.
import torch


def cases():
    cases = []
    fixed = [
        [0.0], [1.0], [-1.0], [0.0, 1.0, -1.0, 2.0], [0.0] * 16,
        [10.0, 20.0, 100.0, 1000.0],
        [-10.0, -20.0, -100.0, -1000.0],
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        y = torch.full((len(vals),), 777.0, device="cuda")
        cases.append((x, y, len(vals)))
    for n in [1023, 4096, 50_000_000]:
        x = torch.empty(n, device="cuda").uniform_(-10, 10)
        y = torch.full((n,), 777.0, device="cuda")
        cases.append((x, y, n))
    return cases


def check(args):
    x, y, n = args
    return torch.allclose(y, torch.sigmoid(x), atol=1e-5, rtol=1e-5)
