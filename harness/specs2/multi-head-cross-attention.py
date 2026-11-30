# Phase-2 spec: multi-head-cross-attention (LeetGPU #26, hard).
# Non-causal SDPA: Q (M,H,D), K/V (N,H,D), layout (position, head,
# dim) — element [p,h,d] at ((p*H+h)*D + d). Every query attends to
# all N encoder keys; softmax over the key dim with scale 1/sqrt(D).
# fp32, fp64 ref (mirrors the CUDA harness), tol atol=rtol=2e-3.
# Cases mirror the CUDA spec: statement example, single-key (M=1,N=1
# -> output=V), one-query N=4096, odd D, max H=64/D=256, moderate,
# perf shape M=1024 N=2048 H=16 D=128 (reduced here).
import torch


def _reference(Q, K, V, M, N, H, D):
    scale = 1.0 / (D ** 0.5)
    out = torch.zeros(M, H, D, dtype=torch.float64, device="cuda")
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    for h in range(H):
        Qh = Qd[:, h, :]                       # (M, D)
        Kh = Kd[:, h, :]                       # (N, D)
        Vh = Vd[:, h, :]
        P = torch.softmax(Qh @ Kh.t() * scale, dim=-1)
        out[:, h, :] = P @ Vh
    return out


def cases():
    cases = []
    # statement example (layout (pos, head, dim))
    Q = torch.tensor([1., 0., 0., 1., 0., 1., 1., 0.], device="cuda")
    K = torch.tensor([1., 0., 0., 1., 0., 1., 1., 0., 1., 1., 1., 1.],
                     device="cuda")
    V = torch.tensor([1., 2., 7., 8., 3., 4., 9., 10., 5., 6., 11., 12.],
                     device="cuda")
    Q = Q.view(2, 2, 2)
    K = K.view(3, 2, 2)
    V = V.view(3, 2, 2)
    out = torch.full((2, 2, 2), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 3, 2, 2))
    # M=1, N=1: softmax over single key -> output = V
    g = torch.Generator(device="cuda").manual_seed(26)
    M, N, H, D = 1, 1, 2, 4
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    # M=1, N=4096: max keys, single query row (reduced to 2048)
    M, N, H, D = 1, 2048, 2, 16
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    # odd D
    M, N, H, D = 8, 16, 2, 7
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    # D=256 max, H=64 max, small M,N
    M, N, H, D = 4, 8, 64, 256
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    # moderate
    M, N, H, D = 64, 128, 4, 32
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    # perf shape M=1024 N=2048 H=16 D=128 (reduced to M=256 N=512)
    M, N, H, D = 256, 512, 16, 128
    Q = torch.randn(M, H, D, device="cuda", generator=g)
    K = torch.randn(N, H, D, device="cuda", generator=g)
    V = torch.randn(N, H, D, device="cuda", generator=g)
    out = torch.full((M, H, D), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, N, H, D))
    return cases


def check(args):
    Q, K, V, out, M, N, H, D = args
    ref = _reference(Q, K, V, M, N, H, D)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
