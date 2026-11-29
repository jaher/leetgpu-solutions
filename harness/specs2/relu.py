# Phase-2 spec: relu (LeetGPU #21).
# output = max(0, input), fp32, N up to 25M. Output pre-filled with 777
# and compared exactly (ReLU of a float is exact).
import torch


def cases():
    cases = []
    fixed = [
        torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device="cuda"),
        torch.tensor([2.0], device="cuda"),
        torch.tensor([-1.0, 1.0], device="cuda"),
        torch.tensor([0.0, -0.0, 0.0], device="cuda"),  # zero signs
        torch.tensor([1e-6, -1e-6, 1e6, -1e6], device="cuda"),
    ]
    for t in fixed:
        o = torch.full((t.numel(),), 777.0, device="cuda")
        cases.append((t, o, t.numel()))
    for n in [1023, 4096, 25_000_000]:
        t = torch.empty(n, device="cuda").uniform_(-100.0, 100.0)
        o = torch.full((n,), 777.0, device="cuda")
        cases.append((t, o, n))
    return cases


def check(args):
    inp, o, n = args
    return torch.equal(o, torch.relu(inp))
