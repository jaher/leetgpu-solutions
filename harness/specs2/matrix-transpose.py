# Phase-2 spec: matrix-transpose (LeetGPU #3).
# output(cols, rows) = transpose(input(rows, cols)) fp32; output pre-filled
# with 777 and compared exactly (atol=rtol=1e-5 upstream).
import torch


def cases():
    cases = []
    for r, c in [(2, 3), (3, 1), (2, 2), (1, 4), (4, 1), (4, 6), (8, 8),
                 (16, 12), (32, 8), (8, 32), (1, 1), (517, 307)]:
        a = torch.empty(r, c, device="cuda").uniform_(-10, 10)
        o = torch.full((c, r), 777.0, device="cuda")
        cases.append((a, o, r, c))
    r, c = 7000, 6000
    a = torch.empty(r, c, device="cuda").uniform_(-10, 10)
    o = torch.full((c, r), 777.0, device="cuda")
    cases.append((a, o, r, c))
    return cases


def check(args):
    a, o, r, c = args
    return torch.equal(o, a.transpose(0, 1).contiguous())
