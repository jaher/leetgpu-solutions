# Phase-2 spec: vector-addition (LeetGPU #1).
# C = A + B elementwise, N up to 100M. Output buffer C pre-filled with 777
# (the sentinel discipline from the CUDA specs) and compared exactly.
import torch


def cases():
    cases = []
    for n in [1, 3, 1023, 4096, 25_000_000]:
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        c = torch.full((n,), 777.0, device="cuda")
        cases.append((a, b, c, n))
    return cases


def check(args):
    a, b, c, n = args
    return torch.equal(c, a + b)
