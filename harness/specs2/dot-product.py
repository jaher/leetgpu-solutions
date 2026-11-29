# Phase-2 spec: dot-product (LeetGPU #17).
# result[0] = A . B, fp32, atol=rtol=1e-5. Perf N=4M.
import torch


def cases():
    cases = []
    fixed = [
        ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]),
        ([42.0], [7.0]),
        ([0.0] * 16, [1.0] * 16),
        ([1e6, -1e6], [1e-6, -1e-6]),
        ([-1.0] * 100, [2.0] * 100),
    ]
    for a, b in fixed:
        ta = torch.tensor(a, device="cuda")
        tb = torch.tensor(b, device="cuda")
        r = torch.full((1,), 777.0, device="cuda")
        cases.append((ta, tb, r, len(a)))
    for n in [1023, 4096, 4_194_304]:
        a = torch.empty(n, device="cuda").uniform_(-1, 1)
        b = torch.empty(n, device="cuda").uniform_(-1, 1)
        r = torch.full((1,), 777.0, device="cuda")
        cases.append((a, b, r, n))
    return cases


def check(args):
    a, b, r, n = args
    return torch.allclose(r, torch.dot(a, b), atol=1e-5, rtol=1e-5)
