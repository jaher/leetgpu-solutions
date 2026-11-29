# Phase-2 spec: matrix-copy (LeetGPU #31).
# B(N,N) = A(N,N) fp32; B pre-filled with 777 and compared exactly.
import torch


def cases():
    cases = []
    for n in [2, 4, 1, 5, 8, 1023, 4096]:
        a = torch.empty(n, n, device="cuda").uniform_(-1000, 1000)
        b = torch.full((n, n), 777.0, device="cuda")
        cases.append((a, b, n))
    return cases


def check(args):
    a, b, n = args
    return torch.equal(b, a)
