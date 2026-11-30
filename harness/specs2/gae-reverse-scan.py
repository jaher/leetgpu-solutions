# Phase-2 spec: gae-reverse-scan (LeetGPU #110, medium).
# delta[b,t] = r[b,t] + gamma*V[b,t+1] - V[b,t] (V[b,S] = 0 bootstrap);
# A[b,S-1] = delta[b,S-1]; A[b,t] = delta[b,t] + (gamma*lam)*A[b,t+1]
# (reverse scan, zero carry at the right edge). fp32, fp64 ref
# (mirrors the CUDA harness float reference but accumulated in fp64),
# tol atol=rtol=1e-3. Cases mirror the CUDA spec. Perf B=64 S=4096.
import torch


def _reference(r, v, B, S, gamma, lam):
    decay = gamma * lam
    out = torch.zeros(B, S, dtype=torch.float64, device="cuda")
    rd = r.double()
    vd = v.double()
    for b in range(B):
        carry = 0.0
        for t in range(S - 1, -1, -1):
            nv = vd[b, t + 1] if t + 1 < S else 0.0
            delta = rd[b, t] + gamma * nv - vd[b, t]
            carry = delta + decay * carry
            out[b, t] = carry
    return out


def cases():
    cases = []
    handmade = [
        (1, 1, 0.99, 0.95, [2.0], [0.5]),
        (1, 2, 0.99, 0.95, [1.0, -1.0], [0.0, 0.5]),
        (1, 4, 0.9, 0.5, [1, 2, 3, 4], [0.5, 1, 1.5, 2]),      # example
        (2, 4, 0.99, 0.95, [0.0] * 8, [0.0] * 8),
        (1, 4, 0.0, 0.95, [1, -2, 3, -4], [0.5, 1, -1, 2]),    # gamma=0
        (1, 4, 0.9, 0.0, [1, 2, 3, 4], [0.5, 1, 1.5, 2]),      # lam=0
        (1, 4, 0.99, 0.95, [-1, -2, 3, -4], [1, -1, 2, -2]),
    ]
    for B, S, gamma, lam, r_, v_ in handmade:
        r = torch.tensor(r_, device="cuda").reshape(B, S)
        v = torch.tensor(v_, device="cuda").reshape(B, S)
        a = torch.full((B, S), 777.0, device="cuda")
        cases.append((r, v, a, gamma, lam, B, S))
    g = torch.Generator(device="cuda").manual_seed(110)
    specs = [(4, 16, 0.99, 0.95), (8, 64, 1.0, 1.0), (2, 30, 0.99, 0.95),
             (4, 100, 0.9, 0.8), (2, 257, 0.99, 0.95),
             (16, 1024, 0.99, 0.95), (64, 1024, 0.99, 0.95)]
    for B, S, gamma, lam in specs:
        r = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
        v = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
        a = torch.full((B, S), 777.0, device="cuda")
        cases.append((r, v, a, gamma, lam, B, S))
    return cases


def check(args):
    r, v, a, gamma, lam, B, S = args
    ref = _reference(r, v, B, S, gamma, lam)
    return torch.allclose(a, ref.float(), atol=1e-3, rtol=1e-3)
