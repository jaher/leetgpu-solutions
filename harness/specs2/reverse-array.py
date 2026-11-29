# Phase-2 spec: reverse-array (LeetGPU #19).
# Reverse a float32 array IN PLACE (upstream marks input as "inout";
# reference: input[:] = torch.flip(input, [0])). Compared exactly.
# The expected result is precomputed at case construction (torch.flip of
# the original) and stashed in _expected keyed by id(input).
import torch

_expected = {}


def cases():
    cases = []
    fixed = [
        torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda"),
        torch.tensor([42.0], device="cuda"),
        torch.tensor([0.0] * 16, device="cuda"),
        torch.arange(30, dtype=torch.float32, device="cuda"),
        torch.tensor([1e-6, 1e-7, 1e-8, 1e-9], device="cuda"),
        torch.tensor([1e6, 1e7, -1e6, -1e7], device="cuda"),
    ]
    for t in fixed:
        cases.append((t, t.numel()))
    for n in [32, 1000, 10000, 25_000_000]:
        t = torch.empty(n, device="cuda").uniform_(-1000.0, 1000.0)
        cases.append((t, n))
    for inp, n in cases:
        _expected[id(inp)] = torch.flip(inp, [0]).clone()
    return cases


def check(args):
    inp, n = args
    return torch.equal(inp, _expected[id(inp)])
