# Phase-2 spec: swiglu (LeetGPU #54).
# input(N) split in halves x1, x2; output(N/2) = silu(x1) * x2.
# atol=1e-4, rtol=1e-5. Perf N=100k.
import torch


def cases():
    cases = []
    fixed = [
        [1.0, 2.0, 3.0, 4.0],
        [0.5, 1.0],
        [0.0] * 42,
        [-80.0, 1.0, 80.0, -1.0],
        [1e6, -1e6, 1e-6, -1e-6],
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        y = torch.full((len(vals) // 2,), 777.0, device="cuda")
        cases.append((x, y, len(vals)))
    for n in [1024, 4096, 100_000]:
        x = torch.empty(n, device="cuda").uniform_(-100, 100)
        y = torch.full((n // 2,), 777.0, device="cuda")
        cases.append((x, y, n))
    return cases


def check(args):
    x, y, n = args
    x1, x2 = x.chunk(2)
    return torch.allclose(y, (x1 * torch.sigmoid(x1)) * x2, atol=1e-4, rtol=1e-5)
