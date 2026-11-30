# Phase-2 spec: multi-head-attention (LeetGPU #12, hard).
# MHA: per head h_i (columns [i*dk, (i+1)*dk) of Q/K/V, dk = dm/h):
# softmax(Q_i K_i^T / sqrt(dk)) V_i, concat heads into (N, dm).
# fp32, fp64 ref (mirrors the CUDA harness), tol atol=rtol=1e-3.
# Cases mirror the CUDA spec (handmade examples + shapes up to
# dk=512-wide). Perf N=1024 dm=1024 h=16 (reduced here).
import torch


def _reference(Q, K, V, N, dm, h):
    dk = dm // h
    scale = 1.0 / (dk ** 0.5)
    out = torch.zeros(N, dm, dtype=torch.float64, device="cuda")
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    for head in range(h):
        off = head * dk
        Qh = Qd[:, off:off + dk]
        Kh = Kd[:, off:off + dk]
        Vh = Vd[:, off:off + dk]
        P = torch.softmax(Qh @ Kh.t() * scale, dim=-1)
        out[:, off:off + dk] = P @ Vh
    return out


def cases():
    cases = []
    # statement example 1
    Q = torch.tensor([[1., 0., 2., 3.], [4., 5., 6., 7.]], device="cuda")
    K = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], device="cuda")
    V = torch.tensor([[0.5, 1., 1.5, 2.], [2.5, 3., 3.5, 4.]], device="cuda")
    out = torch.full((2, 4), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 4, 2))
    # example 2: N=1, dm=2, h=1
    Q = torch.tensor([[1.0, 1.0]], device="cuda")
    K = torch.tensor([[1.0, 1.0]], device="cuda")
    V = torch.tensor([[2.0, 3.0]], device="cuda")
    out = torch.full((1, 2), 777.0, device="cuda")
    cases.append((Q, K, V, out, 1, 2, 1))
    # single token single head (CUDA spec n1)
    Q = torch.tensor([[1.0, 1.0]], device="cuda")
    K = torch.tensor([[2.0, 0.0]], device="cuda")
    V = torch.tensor([[3.0, -1.0]], device="cuda")
    out = torch.full((1, 2), 777.0, device="cuda")
    cases.append((Q, K, V, out, 1, 2, 1))
    g = torch.Generator(device="cuda").manual_seed(12)
    specs = [(8, 6, 3), (64, 1024, 16), (256, 256, 8), (16, 1024, 2),
             (64, 1024, 16)]
    for N, dm, h in specs:
        Q = torch.empty(N, dm, device="cuda").uniform_(-1, 1, generator=g)
        K = torch.empty(N, dm, device="cuda").uniform_(-1, 1, generator=g)
        V = torch.empty(N, dm, device="cuda").uniform_(-1, 1, generator=g)
        out = torch.full((N, dm), 777.0, device="cuda")
        cases.append((Q, K, V, out, N, dm, h))
    return cases


def check(args):
    Q, K, V, out, N, dm, h = args
    ref = _reference(Q, K, V, N, dm, h)
    return torch.allclose(out, ref.float(), atol=1e-3, rtol=1e-3)
