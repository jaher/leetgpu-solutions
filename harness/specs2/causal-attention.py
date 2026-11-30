# Phase-2 spec: causal-attention (LeetGPU #53, hard).
# Single-head causal SDPA: softmax(masked(Q K^T / sqrt(d))) V with
# mask j > i -> -inf (query i attends to keys 0..i). fp32, fp64 ref
# (mirrors the CUDA harness), tol atol=rtol=2e-3. Cases mirror the
# CUDA spec: statement examples (hand-checked), M=1, M=2..5 partial
# blocks, d=128, moderate, reduced perf shape.
import torch


def _reference(Q, K, V, M, d):
    scale = 1.0 / (d ** 0.5)
    out = torch.zeros(M, d, dtype=torch.float64, device="cuda")
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    S = Qd @ Kd.t() * scale                    # (M, M)
    mask = torch.tril(torch.ones(M, M, dtype=torch.bool, device="cuda"))
    S = S.masked_fill(~mask, float("-inf"))
    P = torch.softmax(S, dim=-1)
    out = P @ Vd
    return out


def cases():
    cases = []
    # statement example 1: identity Q/K
    Q = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    K = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    V = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], device="cuda")
    out = torch.full((2, 4), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 4))
    # statement example 2
    Q = torch.tensor([[0., 0.], [1., 1.]], device="cuda")
    K = torch.tensor([[1., 0.], [0., 1.]], device="cuda")
    V = torch.tensor([[3., 4.], [5., 6.]], device="cuda")
    out = torch.full((2, 2), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(53)
    # M=1: causal = softmax over the single key
    M, d = 1, 8
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = torch.randn(M, d, device="cuda", generator=g)
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # partial blocks M = 2..5
    for M in (2, 3, 4, 5):
        d = 16
        Q = torch.randn(M, d, device="cuda", generator=g)
        K = torch.randn(M, d, device="cuda", generator=g)
        V = torch.randn(M, d, device="cuda", generator=g)
        out = torch.full((M, d), 777.0, device="cuda")
        cases.append((Q, K, V, out, M, d))
    # d=128
    M, d = 16, 128
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = torch.randn(M, d, device="cuda", generator=g)
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # moderate M=256 d=64 (reference O(M^2) fp64 is fine)
    M, d = 256, 64
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = torch.randn(M, d, device="cuda", generator=g)
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # perf shape M=5000 d=128 (reduced to 1024)
    M, d = 1024, 128
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = torch.randn(M, d, device="cuda", generator=g)
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    return cases


def check(args):
    Q, K, V, out, M, d = args
    ref = _reference(Q, K, V, M, d)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
