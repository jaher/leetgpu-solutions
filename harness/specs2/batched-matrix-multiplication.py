# Phase-2 spec: batched-matrix-multiplication (LeetGPU #30).
# C[b] = A[b] @ B[b] fp32 (BLAS layout), C written in place.
# atol=rtol=1e-5. Perf BATCH=32, 256^3.
import torch


def cases():
    cases = []
    for batch, m, n, k in [(2, 2, 2, 3), (1, 4, 4, 4), (8, 32, 32, 32),
                           (5, 63, 65, 33), (32, 256, 256, 256)]:
        a = torch.empty(batch, m, k, device="cuda").uniform_(-10, 10)
        b = torch.empty(batch, k, n, device="cuda").uniform_(-10, 10)
        c = torch.empty(batch, m, n, device="cuda")
        cases.append((a, b, c, batch, m, n, k))
    return cases


def check(args):
    a, b, c, batch, m, n, k = args
    ref = torch.bmm(a, b)
    return torch.allclose(c, ref, atol=1e-5, rtol=1e-5)
