# Phase-2 spec: 3d-subarray-sum (LeetGPU #49).
# sum over input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL], int32 exact
# (perf range sums < 2^31: values [1,11] over ~1.2e8 terms). Exact compare.
# Layout: ((d * m) + r) * k + c (depth-major, matching the harness ref).
# Perf 500^3, depth[11..498], rows[0..499], cols[0..499].
import torch


def cases():
    cases = []
    fixed = [
        ([1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 2, 0, 1, 0, 1, 0, 1),
        ([1, 2, 3, 4, 5, 6, 7, 8], 2, 2, 2, 1, 1, 0, 1, 0, 1),
        ([9, 8, 7, 6, 5, 4, 3, 2], 2, 2, 2, 0, 1, 1, 1, 0, 1),
    ]
    for vals, n, m, k, sd, ed, sr, er, sc, ec in fixed:
        x = torch.tensor(vals, dtype=torch.int32, device="cuda")
        o = torch.zeros(1, dtype=torch.int32, device="cuda")
        cases.append((x, o, n, m, k, sd, ed, sr, er, sc, ec))
    # random medium
    x = torch.randint(-5, 6, (64, 64, 64), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 64, 64, 64, 5, 60, 10, 50, 3, 55))
    # perf shape
    x = torch.randint(1, 12, (500, 500, 500), device="cuda", dtype=torch.int32)
    o = torch.zeros(1, dtype=torch.int32, device="cuda")
    cases.append((x, o, 500, 500, 500, 11, 498, 0, 499, 0, 499))
    return cases


def check(args):
    x, o, n, m, k, sd, ed, sr, er, sc, ec = args
    # layout ((d*m)+r)*k+c -> view (n, m, k)
    v = x.view(n, m, k)
    ref = v[sd:ed + 1, sr:er + 1, sc:ec + 1].long().sum().item()
    return int(o.item()) == ref
