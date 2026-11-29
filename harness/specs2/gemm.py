# Phase-2 spec: gemm (LeetGPU #22).
# fp16 GEMM with fp32 accumulate: C = alpha*(A@B) + beta*C_in, all fp16
# in/out (C mutated in place). atol=rtol=0.05. Perf 1024^3.
# The original C is snapshotted at case construction (solve mutates it).
import torch

_orig_c = {}


def cases():
    cases = []
    for m, n, k, alpha, beta in [(2, 2, 2, 1.0, 1.0), (1, 5, 3, 0.5, 2.0),
                                 (64, 64, 64, 1.0, 0.0), (256, 192, 128, 1.0, 1.0),
                                 (1024, 1024, 1024, 1.0, 1.0)]:
        a = torch.empty(m, k, device="cuda", dtype=torch.float16).uniform_(-1, 1)
        b = torch.empty(k, n, device="cuda", dtype=torch.float16).uniform_(-1, 1)
        c = torch.empty(m, n, device="cuda", dtype=torch.float16).uniform_(-1, 1)
        _orig_c[id(c)] = c.clone()
        cases.append((a, b, c, m, n, k, alpha, beta))
    return cases


def check(args):
    a, b, c, m, n, k, alpha, beta = args
    c0 = _orig_c[id(c)].float()
    ref = (alpha * (a.float() @ b.float()) + beta * c0).half()
    return torch.allclose(c.float(), ref.float(), atol=0.05, rtol=0.05)
