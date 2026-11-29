# Phase-2 spec: reduction (LeetGPU #4).
# Sum N fp32 values into output[0]; the reference sums in fp64 then
# converts back (atol=rtol=1e-5 vs that). We check against torch.sum in
# fp64 for the same numerics. Perf N=4M.
import torch


def cases():
    cases = []
    fixed = [
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        [42.0],
        [0.0] * 16,
        [1e6, -1e6, 1e-6, -1e-6],
        [-1.0] * 100,
    ]
    for vals in fixed:
        x = torch.tensor(vals, device="cuda")
        o = torch.full((1,), 777.0, device="cuda")
        cases.append((x, o, len(vals)))
    for n in [1023, 4096, 4_194_304]:
        x = torch.empty(n, device="cuda").uniform_(0.0, 1000.0)
        o = torch.full((1,), 777.0, device="cuda")
        cases.append((x, o, n))
    return cases


def check(args):
    x, o, n = args
    ref = torch.sum(x.double()).float()
    return torch.allclose(o, ref, atol=1e-5, rtol=1e-5)
