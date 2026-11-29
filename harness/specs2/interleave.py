# Phase-2 spec: interleave (LeetGPU #63).
# output(2N) = [A[0], B[0], A[1], B[1], ...], fp32. Output pre-filled with
# 777 and compared exactly. Perf N=25M each.
import torch


def cases():
    cases = []
    fixed = [
        ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]),
        ([42.0], [7.0]),
        ([0.0] * 16, [1.0] * 16),
    ]
    for a, b in fixed:
        ta = torch.tensor(a, device="cuda")
        tb = torch.tensor(b, device="cuda")
        o = torch.full((2 * len(a),), 777.0, device="cuda")
        cases.append((ta, tb, o, len(a)))
    for n in [1023, 4096, 25_000_000]:
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        o = torch.full((2 * n,), 777.0, device="cuda")
        cases.append((a, b, o, n))
    return cases


def check(args):
    a, b, o, n = args
    ref = torch.empty(2 * n, device="cuda")
    ref[0::2] = a
    ref[1::2] = b
    return torch.equal(o, ref)
