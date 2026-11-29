# Phase-2 spec: fp16-batched-matmul (LeetGPU #57).
# C[b] = A[b] @ B[b], fp16 in/out, fp32 accumulate (reference upcasts).
# C written in place. atol=rtol=0.05. Perf BATCH=32, 256^3.
# Original C not needed (no beta term — C is pure output).
import torch


def cases():
    cases = []
    for batch, m, n, k in [(2, 2, 2, 3), (1, 4, 4, 4), (8, 32, 32, 32),
                           (5, 63, 65, 33), (32, 256, 256, 256)]:
        a = torch.empty(batch, m, k, device="cuda", dtype=torch.float16).uniform_(-5, 5)
        b = torch.empty(batch, k, n, device="cuda", dtype=torch.float16).uniform_(-5, 5)
        c = torch.empty(batch, m, n, device="cuda", dtype=torch.float16)
        cases.append((a, b, c, batch, m, n, k))
    return cases


def check(args):
    a, b, c, batch, m, n, k = args
    ref = torch.bmm(a.float(), b.float()).half()
    return torch.allclose(c.float(), ref.float(), atol=0.05, rtol=0.05)
