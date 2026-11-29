# Phase-2 spec: leaky-relu (LeetGPU #23).
# f(x) = x if x > 0 else 0.01*x (reference: torch.where(input > 0, input,
# 0.01*input)); alpha=0.01, atol=rtol=1e-6. Perf N=50M.
import torch


def cases():
    cases = []
    fixed = [
        torch.tensor([1.0, -2.0, 3.0, -4.0], device="cuda"),
        torch.tensor([0.0, -0.0], device="cuda"),
        torch.tensor([1e-8, -1e-8, 1e8, -1e8], device="cuda"),
        torch.tensor([-2.0], device="cuda"),
    ]
    for t in fixed:
        o = torch.full((t.numel(),), 777.0, device="cuda")
        cases.append((t, o, t.numel()))
    for n in [1023, 4096, 50_000_000]:
        t = torch.empty(n, device="cuda").uniform_(-1000.0, 1000.0)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((t, o, n))
    return cases


def check(args):
    inp, o, n = args
    return torch.allclose(o, torch.where(inp > 0, inp, 0.01 * inp),
                          atol=1e-6, rtol=1e-6)
