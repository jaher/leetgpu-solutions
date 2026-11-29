# Phase-2 spec: subarray-sum (LeetGPU #47).
# output[0] = sum input[S..E] inclusive, int32 exact (the perf range sums
# to < 2^31 by construction: values [1,11] over ~98M terms). Exact compare.
# Perf N=100M, S=17651, E=98765431.
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 4, 5], 1, 3),
        ([5], 0, 0),
        ([1, 2, 3], 0, 2),
        ([7, -1, -1, 7], 1, 2),
    ]
    for vals, s, e in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, len(vals), s, e))
    # random medium
    x = torch.randint(-5, 6, (1_000_000,), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 1_000_000, 1000, 999_000))
    # perf shape: values [1,11] over 100M — range sum fits int32
    x = torch.randint(1, 12, (100_000_000,), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 100_000_000, 17651, 98_765_431))
    return cases


def check(args):
    x, o, n, s, e = args
    ref = x[s:e + 1].long().sum().item()
    return int(o.item()) == ref
