# Phase-2 spec: sparse-matrix-vector-multiplication (LeetGPU #18).
# y = A @ x where A is a DENSE M*N row-major buffer (nnz informational);
# reference does a dense matvec. atol=rtol=1e-3. Perf M=1000, N=10000
# with ~65% zeros.
import torch


def cases():
    cases = []
    for m, n in [(3, 4), (2, 2), (3, 3), (2, 3), (64, 128), (1, 1), (1, 7)]:
        a = torch.empty(m, n, device="cuda").uniform_(-10, 10)
        if m * n >= 128:
            # mimic the perf-test density: ~65% zeros
            mask = torch.rand(m, n, device="cuda") < 0.65
            a = a * (~mask).float()
        x = torch.empty(n, device="cuda").uniform_(-5, 5)
        y = torch.full((m,), 777.0, device="cuda")
        cases.append((a, x, y, m, n, m * n))
    m, n = 1000, 10000
    a = torch.empty(m, n, device="cuda").uniform_(-10, 10)
    mask = torch.rand(m, n, device="cuda") < 0.65
    a = a * (~mask).float()
    x = torch.empty(n, device="cuda").uniform_(-5, 5)
    y = torch.full((m,), 777.0, device="cuda")
    cases.append((a, x, y, m, n, 3_500_000))
    return cases


def check(args):
    a, x, y, m, n, nnz = args
    # fp64 matvec reference (mirrors the harness's fp64 accumulation)
    ref = (a.double() @ x.double()).float()
    return torch.allclose(y, ref, atol=1e-3, rtol=1e-3)
