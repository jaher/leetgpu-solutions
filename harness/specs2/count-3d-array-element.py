# Phase-2 spec: count-3d-array-element (LeetGPU #45).
# count of input == P over N x M x K int32. Exact integer output.
# Perf 500^3 = 125M, values [1,3), P=2.
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 4, 2, 2], 1, 2, 3, 2),
        ([9, 9], 2, 1, 1, 9),
    ]
    for vals, n, m, k, p in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, n, m, k, p))
    # random medium
    x = torch.randint(1, 5, (64, 64, 64), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 64, 64, 64, 3))
    # perf shape 500^3
    x = torch.randint(1, 3, (500, 500, 500), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 500, 500, 500, 2))
    return cases


def check(args):
    x, o, n, m, k, p = args
    ref = (x == p).sum()
    return o.item() == ref.item()
