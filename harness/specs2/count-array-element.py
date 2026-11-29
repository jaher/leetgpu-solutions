# Phase-2 spec: count-array-element (LeetGPU #43).
# output[0] = count of elements equal to K (int32), exact compare.
# Perf N=100M.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([1, 2, 3, 4, 1], device="cuda", dtype=torch.int32), 1),
        (torch.tensor([7], device="cuda", dtype=torch.int32), 7),
        (torch.tensor([7], device="cuda", dtype=torch.int32), 8),
        (torch.tensor([5] * 100, device="cuda", dtype=torch.int32), 5),
        (torch.tensor([-3, 0, -3], device="cuda", dtype=torch.int32), -3),
    ]
    for x, k in fixed:
        o = torch.full((1,), 999, device="cuda", dtype=torch.int32)
        cases.append((x, o, x.numel(), k))
    for n in [1023, 4096, 100_000_000]:
        x = torch.randint(1, 100001, (n,), device="cuda", dtype=torch.int32)
        o = torch.full((1,), 999, device="cuda", dtype=torch.int32)
        cases.append((x, o, n, 501010))  # absent value -> 0
    return cases


def check(args):
    x, o, n, k = args
    return o.item() == (x == k).sum().item()
