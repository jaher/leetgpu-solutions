# Phase-2 spec: 2d-subarray-sum (LeetGPU #48).
# sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact (perf range sums
# < 2^31: values [1,11] over ~1e8 terms). Exact compare.
# Perf 10000x10000, rows[0..9998], cols[1..9999].
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 4, 5, 6, 7, 8, 9], 3, 3, 0, 1, 1, 2),   # 23
        ([1, 2, 3, 4], 2, 2, 0, 1, 0, 1),                   # full
        ([5, 6], 1, 2, 0, 0, 1, 1),                         # single elem
    ]
    for vals, n, m, sr, er, sc, ec in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, n, m, sr, er, sc, ec))
    # random medium
    x = torch.randint(-5, 6, (512, 512), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 512, 512, 10, 500, 20, 400))
    # perf shape
    x = torch.randint(1, 12, (10000, 10000), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 10000, 10000, 0, 9998, 1, 9999))
    return cases


def check(args):
    x, o, n, m, sr, er, sc, ec = args
    ref = x.view(n, m)[sr:er + 1, sc:ec + 1].long().sum().item()
    return int(o.item()) == ref
