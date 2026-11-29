# Phase-2 spec: scatter-add (LeetGPU #125).
# output.zero_(); output.index_add_(0, index, src) — row-scatter with
# additive duplicates. atol=rtol=1e-4. Perf N=1M, D=128, M=50000.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], device="cuda"),
         torch.tensor([0, 2, 0, 1], device="cuda", dtype=torch.int32), 4, 2, 3),
        (torch.tensor([[1.0]], device="cuda"),
         torch.tensor([0], device="cuda", dtype=torch.int32), 1, 1, 1),
    ]
    for s, ix, n, d, m in fixed:
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((s, ix, o, n, d, m))
    for n, d, m in [(64, 8, 16), (1024, 32, 256), (1_000_000, 128, 50_000)]:
        s = torch.empty(n, d, device="cuda").uniform_(-1, 1)
        ix = torch.randint(0, m, (n,), device="cuda", dtype=torch.int32)
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((s, ix, o, n, d, m))
    return cases


def check(args):
    s, ix, o, n, d, m = args
    ref = torch.zeros(m, d, device="cuda")
    ref.index_add_(0, ix.long(), s)
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
