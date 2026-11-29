# Phase-2 spec: rope-embedding (LeetGPU #61).
# rotate-half RoPE: out = Q*cos + rotate_half(Q)*sin where
# rotate_half(Q) = [-Q[D/2:], Q[:D/2]]. Tables are (M, D), arbitrary
# (the perf test uses random halves, not real cos/sin). atol=rtol=1e-4.
# Perf M=1M, D=128.
import torch


def _half_split(t):
    d = t.shape[1]
    t[:, d // 2:] = t[:, : d // 2]
    return t


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 0.0, 2.0, 3.0]], device="cuda"), 1, 4),
        (torch.randn(64, 32, device="cuda"), 64, 32),
        (torch.randn(517, 128, device="cuda"), 517, 128),
    ]
    for q, m, d in fixed:
        cos = _half_split(torch.randn(m, d, device="cuda"))
        sin = _half_split(torch.randn(m, d, device="cuda"))
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((q, cos, sin, o, m, d))
    m, d = 1_048_576, 128
    q = torch.randn(m, d, device="cuda")
    cos = _half_split(torch.randn(m, d, device="cuda"))
    sin = _half_split(torch.randn(m, d, device="cuda"))
    o = torch.full((m, d), 777.0, device="cuda")
    cases.append((q, cos, sin, o, m, d))
    return cases


def check(args):
    q, cos, sin, o, m, d = args
    x1 = q[..., : d // 2]
    x2 = q[..., d // 2:]
    rotated = torch.cat((-x2, x1), dim=-1)
    ref = (q * cos) + (rotated * sin)
    return torch.allclose(o, ref, atol=1e-4, rtol=1e-4)
