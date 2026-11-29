# Phase-2 spec: top-k-selection (LeetGPU #29).
# output = top-k values of input, largest first, sorted descending
# (torch.topk semantics). atol=1e-5, rtol=0 (values compared exactly up
# to atol). Perf N=50M, k=100.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0], device="cuda"), 3),
        (torch.tensor([7.0], device="cuda"), 1),
        (torch.tensor([-5.0, -1.0, -3.0], device="cuda"), 2),
        (torch.tensor([2.0] * 50, device="cuda"), 10),  # all ties
    ]
    for x, k in fixed:
        o = torch.full((k,), 777.0, device="cuda")
        cases.append((x, o, x.numel(), k))
    for n, k in [(1024, 10), (4096, 100), (50_000_000, 100)]:
        x = torch.empty(n, device="cuda").uniform_(-1e6, 1e6)
        o = torch.full((k,), 777.0, device="cuda")
        cases.append((x, o, n, k))
    return cases


def check(args):
    x, o, n, k = args
    ref = torch.topk(x, k, largest=True).values
    return torch.allclose(o, ref, atol=1e-5, rtol=0.0) and bool(
        (o[1:] <= o[:-1]).all())
