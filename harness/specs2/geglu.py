# Phase-2 spec: geglu (LeetGPU #65).
# input(N) split in halves x1, x2 (contiguous blocks);
# output(N/2) = x1 * gelu(x2) where gelu is the EXACT erf formulation.
# NOTE: opposite gating vs SwiGLU — here the SECOND half is gated.
# atol=rtol=1e-4. Perf N=1M.
import math
import torch


def cases():
    cases = []
    fixed = [
        [1.0, 1.0],
        [2.0, -1.0, 1.0, 0.5],
        [0.0] * 16,
        [-80.0, 1.0, 80.0, -1.0],
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        y = torch.full((len(vals) // 2,), 777.0, device="cuda")
        cases.append((x, y, len(vals)))
    for n in [1024, 4096, 1_000_000]:
        x = torch.empty(n, device="cuda").uniform_(-100, 100)
        y = torch.full((n // 2,), 777.0, device="cuda")
        cases.append((x, y, n))
    return cases


def check(args):
    x, y, n = args
    x1, x2 = x.chunk(2)
    gelu = 0.5 * x2 * (1.0 + torch.erf(x2 / math.sqrt(2.0)))
    return torch.allclose(y, x1 * gelu, atol=1e-4, rtol=1e-4)
