# Phase-2 spec: matrix-power (LeetGPU #37).
# output = input^P, N x N fp32, P >= 1. Reference: binary exponentiation
# with fp64 repeated multiplies (mirrors the harness). atol=rtol=1e-3
# (compare_f). Perf N=512, P=3.
import torch


def cases():
    cases = []
    for n, p in [(2, 1), (3, 2), (4, 3), (8, 5), (32, 7), (64, 3)]:
        a = torch.empty(n, n, device="cuda").uniform_(-1, 1)
        o = torch.full((n, n), 777.0, device="cuda")
        cases.append((a, o, n, p))
    return cases


def check(args):
    a, o, n, p = args
    # fp64 binary exponentiation (mirrors the harness reference)
    cur = torch.eye(n, dtype=torch.float64, device=a.device)
    base = a.double()
    pp = p
    while pp > 0:
        if pp & 1:
            cur = cur @ base
        pp >>= 1
        if pp > 0:
            base = base @ base
    return torch.allclose(o, cur.float(), atol=1e-3, rtol=1e-3)
