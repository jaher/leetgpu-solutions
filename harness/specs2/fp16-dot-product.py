# Phase-2 spec: fp16-dot-product (LeetGPU #58).
# result[0] = A . B, fp16 in/out with fp32 accumulate (reference upcasts),
# atol=rtol=0.05. Perf N=100M.
import torch


def cases():
    cases = []
    fixed = [
        ([1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]),
        ([2.0], [3.0]),
        ([0.0] * 16, [1.0] * 16),
        ([100.0] * 100, [200.0] * 100),
    ]
    for a, b in fixed:
        ta = torch.tensor(a, device="cuda", dtype=torch.float16)
        tb = torch.tensor(b, device="cuda", dtype=torch.float16)
        r = torch.full((1,), 777.0, device="cuda", dtype=torch.float16)
        cases.append((ta, tb, r, len(a)))
    for n in [1023, 4096, 100_000_000]:
        ta = torch.empty(n, device="cuda", dtype=torch.float16).uniform_(-1, 1)
        tb = torch.empty(n, device="cuda", dtype=torch.float16).uniform_(-1, 1)
        r = torch.full((1,), 777.0, device="cuda", dtype=torch.float16)
        cases.append((ta, tb, r, n))
    return cases


def check(args):
    a, b, r, n = args
    ref = torch.dot(a.float(), b.float()).half()
    return torch.allclose(r.float(), ref.float(), atol=0.05, rtol=0.05)
