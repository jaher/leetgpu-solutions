# Phase-2 spec: layer-normalization (LeetGPU #113).
# Row-wise LayerNorm over C (biased var): out = w * (x - mean)/sqrt(var
# + eps) + b. atol=rtol=1e-4. Perf N=65536, C=512.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 0.0, 1.0]], device="cuda"), 1e-5),
        (torch.tensor([[5.0]], device="cuda"), 1e-5),
        (torch.tensor([[0.0] * 16, [1e3, -1e3] * 8], device="cuda"), 1e-5),
    ]
    for x, eps in fixed:
        n, c = x.shape
        w = torch.ones(c, device="cuda")
        b = torch.zeros(c, device="cuda")
        o = torch.full((n, c), 777.0, device="cuda")
        cases.append((x, w, b, o, n, c, eps))
    for n, c in [(64, 32), (1000, 257), (65536, 512)]:
        x = torch.empty(n, c, device="cuda").uniform_(-5, 10)
        w = torch.empty(c, device="cuda").uniform_(0.5, 2.0)
        b = torch.empty(c, device="cuda").uniform_(-1, 1)
        o = torch.full((n, c), 777.0, device="cuda")
        cases.append((x, w, b, o, n, c, 1e-5))
    return cases


def check(args):
    x, w, b, o, n, c, eps = args
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True, unbiased=False)
    ref = w * (x - mean) / torch.sqrt(var + eps) + b
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
