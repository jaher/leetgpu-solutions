# Phase-2 spec: decaying-causal-attention (LeetGPU #92, medium).
# output = (Q K^T / sqrt(D) ⊙ mask) V, mask[n,m] = gamma^(n-m) for
# m <= n else 0 — no softmax (RetNet parallel form). fp32 I/O, fp64
# ref (mirrors the CUDA harness), tol 1e-3. Cases mirror the CUDA
# spec's (N, D, gamma, kind, seed) tuples.
import torch


def _reference(Q, K, V, N, D, gamma):
    scale = 1.0 / (D ** 0.5)
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    S = (Qd @ Kd.t()) * scale
    idx = torch.arange(N, device="cuda")
    diff = idx[:, None] - idx[None, :]
    mask = torch.where(diff >= 0, torch.pow(gamma, diff.double()),
                       torch.zeros((), dtype=torch.float64,
                                   device="cuda"))
    return (S * mask) @ Vd


def cases():
    cases = []
    specs = [
        (1, 4, 0.9, 0, 1), (2, 4, 0.5, 0, 2), (4, 8, 1.0, 0, 3),
        (4, 8, 0.1, 0, 4), (8, 16, 0.9, 1, 5), (16, 16, 0.8, 2, 6),
        (32, 32, 0.9, 0, 7), (64, 64, 0.8, 0, 8), (30, 32, 0.95, 0, 9),
        (100, 64, 0.9, 0, 10),
    ]
    for N, D, gamma, kind, seed in specs:
        g = torch.Generator(device="cuda").manual_seed(seed)
        V = torch.randn(N, D, device="cuda", generator=g)
        if kind == 1:
            Q = torch.zeros(N, D, device="cuda")
            K = torch.zeros(N, D, device="cuda")
        elif kind == 2:
            Q = -torch.randn(N, D, device="cuda", generator=g)
            K = -torch.randn(N, D, device="cuda", generator=g)
            V = -V
        else:
            Q = torch.randn(N, D, device="cuda", generator=g)
            K = torch.randn(N, D, device="cuda", generator=g)
        out = torch.full((N, D), 777.0, device="cuda")
        cases.append((Q, K, V, out, N, D, gamma))
    return cases


def check(args):
    Q, K, V, out, N, D, gamma = args
    ref = _reference(Q, K, V, N, D, gamma)
    return torch.allclose(out, ref.float(), atol=1e-3, rtol=1e-3)
