# Phase-2 spec: max-subarray-sum (LeetGPU #51).
# max sum of any contiguous window of EXACTLY window_size elements,
# int32. Reference: sliding window (mirrors the harness). Exact compare.
# Perf N=50000, W=25000, values [-10, 11).
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 4, 5], 2),
        ([5, -1, -1, -1, 5], 2),
        ([3], 1),
        ([-5, -3, -8], 2),
        ([2, 2, 2, 2], 4),
    ]
    for vals, w in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, len(vals), w))
    # random medium
    x = torch.randint(-10, 11, (10000,), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 10000, 137))
    # perf shape
    x = torch.randint(-10, 11, (50000,), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 50000, 25000))
    return cases


def check(args):
    x, o, n, w = args
    # sliding window in int64 (mirrors the harness reference)
    cs = torch.cumsum(x.long(), 0)
    # window sum ending at i (i >= w-1): cs[i] - (cs[i-w] if i>=w else 0)
    sums = cs[w - 1:].clone()
    sums[1:] -= cs[:n - w]
    ref = int(sums.max().item())
    return int(o.item()) == ref
