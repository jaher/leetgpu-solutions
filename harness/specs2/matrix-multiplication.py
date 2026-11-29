# Phase-2 spec: matrix-multiplication (LeetGPU #2).
# C(M,K) = A(M,N) @ B(N,K) fp32 — note the upstream naming: N is the
# contraction dim, K the output width. Output C pre-filled with 777 and
# compared with the matmul-family tolerance (atol=rtol=1e-4).
import torch


def cases():
    cases = []
    # basic/edge shapes from the upstream functional tests
    for m, n, k in [(2, 2, 2), (1, 3, 1), (3, 3, 3), (2, 3, 1),
                    (4, 4, 4), (8, 6, 10), (16, 12, 20), (32, 8, 16),
                    (8, 16, 32), (1, 1, 1), (1, 5, 3), (5, 3, 1)]:
        a = torch.empty(m, n, device="cuda").uniform_(-10, 10)
        b = torch.empty(n, k, device="cuda").uniform_(-10, 10)
        c = torch.full((m, k), 777.0, device="cuda")
        cases.append((a, b, c, m, n, k))
    # perf shape
    m, n, k = 8192, 6144, 4096
    a = torch.empty(m, n, device="cuda").uniform_(-10, 10)
    b = torch.empty(n, k, device="cuda").uniform_(-10, 10)
    c = torch.full((m, k), 777.0, device="cuda")
    cases.append((a, b, c, m, n, k))
    return cases


def check(args):
    a, b, c, m, n, k = args
    return torch.allclose(c, a @ b, atol=1e-4, rtol=1e-4)
