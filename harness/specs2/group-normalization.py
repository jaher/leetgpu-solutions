# Phase-2 spec: group-normalization (LeetGPU #105).
# GroupNorm (N, C, H, W) into G groups: per (n, g) mean/var over
# (C/G)*H*W using E[x^2] - mean^2 (the CUDA reference form), normalize,
# scale/shift by gamma/beta. fp32, fp64 ref (same E[x^2] form), tol
# atol=rtol=1e-4. Cases mirror the CUDA spec list. eps=1e-5. Perf
# N=8 C=512 H=W=64 G=32 (reduced).
import torch


def _reference(x, gamma, beta, N, C, H, W, G, eps):
    HW = H * W
    cg = C // G
    ref = torch.zeros(N, C, H, W, dtype=torch.float64, device="cuda")
    xd = x.double()
    for n in range(N):
        for g in range(G):
            s = xd[n, g * cg:(g + 1) * cg].sum()
            ss = (xd[n, g * cg:(g + 1) * cg] ** 2).sum()
            cnt = cg * HW
            mean = s / cnt
            var = ss / cnt - mean * mean
            inv = 1.0 / torch.sqrt(var + eps)
            for c in range(cg):
                ch = g * cg + c
                ref[n, ch] = (xd[n, ch] - mean) * inv * gamma[ch].double() \
                    + beta[ch].double()
    return ref


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(105)
    specs = [  # (N, C, H, W, G, kind, gs, gb, bs, bb)
        (1, 4, 2, 2, 2, 0, 2, 1.0, 1.0, 0.0, 0.0),
        (2, 8, 4, 4, 1, 1, 0, 0.5, 1.5, -1.0, 1.0),
        (2, 4, 3, 3, 4, 2, 0, 1.0, 1.0, 0.0, 0.0),
        (2, 8, 4, 4, 2, 3, 1, 1.0, 1.0, 0.0, 0.0),
        (2, 6, 4, 4, 3, 4, 0, 0.5, 2.0, -2.0, 2.0),
        (3, 12, 7, 7, 4, 5, 0, 0.5, 2.0, -1.0, 1.0),
        (4, 32, 16, 16, 8, 6, 0, 0.5, 1.5, -0.5, 0.5),
        (2, 16, 8, 32, 4, 8, 0, 0.8, 1.2, -0.5, 0.5),
        (8, 256, 64, 64, 32, 9, 0, 0.5, 1.5, -0.5, 0.5),
    ]
    for N, C, H, W, G, kind, seed, gs, gb, bs, bb in specs:
        if kind == 1:
            x = torch.zeros(N, C, H, W, device="cuda")
        elif kind == 2:
            x = torch.empty(N, C, H, W, device="cuda").uniform_(0.0, 3.0,
                                                                generator=g)
        else:
            x = torch.empty(N, C, H, W, device="cuda").uniform_(-3, 3,
                                                                generator=g)
        gamma = torch.empty(C, device="cuda").uniform_(gs, gb, generator=g)
        beta = torch.empty(C, device="cuda").uniform_(bs, bb, generator=g)
        y = torch.full((N, C, H, W), 777.0, device="cuda")
        cases.append((x, gamma, beta, y, N, C, H, W, G, 1e-5))
    # statement example 1: G=2 channels {0,1} mean 2 var 1; {2,3} mean 4 var 4
    x = torch.zeros(1, 4, 2, 2, device="cuda")
    x[0, 0] = 1.0
    x[0, 1] = 3.0
    x[0, 2] = 2.0
    x[0, 3] = 6.0
    gamma = torch.ones(4, device="cuda")
    beta = torch.zeros(4, device="cuda")
    y = torch.full((1, 4, 2, 2), 777.0, device="cuda")
    cases.append((x, gamma, beta, y, 1, 4, 2, 2, 2, 1e-5))
    return cases


def check(args):
    x, gamma, beta, y, N, C, H, W, G, eps = args
    ref = _reference(x, gamma, beta, N, C, H, W, G, eps)
    return torch.allclose(y, ref.float(), atol=1e-4, rtol=1e-4)
