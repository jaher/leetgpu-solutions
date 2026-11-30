# Phase-2 spec: linear-recurrence (LeetGPU #82, medium).
# h[b,0]=x[b,0]; h[b,t]=a[b,t]*h[b,t-1]+x[b,t] (fp32 in/out, fp64 ref —
# mirrors the CUDA harness's double-carry reference). tol atol=rtol=1e-3
# (compare_f 1e-3/1e-3). Cases: single-element, small, a=0 (h=x), a=1
# (cumsum), random a in [0,1), perf B=64 L=16384 (reduced L).
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(5)
    specs = [(1, 1), (1, 4), (4, 16), (8, 100), (64, 4096)]
    for B, L in specs:
        a = torch.rand(B, L, device="cuda", generator=g)
        x = torch.empty(B, L, device="cuda").uniform_(-2, 2, generator=g)
        h = torch.full((B, L), float("nan"), device="cuda")
        cases.append((a, x, h, B, L))
    # a = 0: h = x
    B, L = 4, 64
    a = torch.zeros(B, L, device="cuda")
    x = torch.empty(B, L, device="cuda").uniform_(-2, 2, generator=g)
    h = torch.full((B, L), float("nan"), device="cuda")
    cases.append((a, x, h, B, L))
    # a = 1: h = cumsum(x)
    a = torch.ones(B, L, device="cuda")
    x = torch.empty(B, L, device="cuda").uniform_(-2, 2, generator=g)
    h = torch.full((B, L), float("nan"), device="cuda")
    cases.append((a, x, h, B, L))
    return cases


def check(args):
    a, x, h, B, L = args
    ad = a.double()
    xd = x.double()
    # sequential fp64 reference (like the CUDA harness's double carry)
    carry = xd[:, 0].clone()
    ref = torch.empty(B, L, dtype=torch.float64, device="cuda")
    ref[:, 0] = carry
    for t in range(1, L):
        carry = ad[:, t] * carry + xd[:, t]
        ref[:, t] = carry
    return torch.allclose(h, ref.float(), atol=1e-3, rtol=1e-3)
