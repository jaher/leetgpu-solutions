# Phase-2 spec: count-2d-array-element (LeetGPU #44).
# count of input[i] == K over N x M int32. Exact integer output.
# Perf 10000x10000 (100M), values [1,3), K=1.
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 2], 2, 2, 2),
        ([7, 7, 7], 3, 1, 7),
        ([0, 1, 1, 0, 1], 1, 5, 1),
    ]
    for vals, r, c, k in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, r, c, k))
    # random medium
    x = torch.randint(1, 4, (512, 512), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 512, 512, 2))
    # perf shape 10000x10000
    x = torch.randint(1, 3, (10000, 10000), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 10000, 10000, 1))
    return cases


def check(args):
    x, o, r, c, k = args
    ref = (x == k).sum()
    return o.item() == ref.item()
