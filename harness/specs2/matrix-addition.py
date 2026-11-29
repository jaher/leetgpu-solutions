# Phase-2 spec: matrix-addition (LeetGPU #8).
# C(N,N) = A + B fp32; C pre-filled with 777, exact compare. Perf N=4096.
import torch


def cases():
    cases = []
    for n in [2, 1, 5, 1023, 4096]:
        a = torch.empty(n, n, device="cuda").uniform_(-1000, 1000)
        b = torch.empty(n, n, device="cuda").uniform_(-1000, 1000)
        c = torch.full((n, n), 777.0, device="cuda")
        cases.append((a, b, c, n))
    return cases


def check(args):
    a, b, c, n = args
    return torch.equal(c, a + b)
