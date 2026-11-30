# Phase-2 spec: sliding-window-attn (LeetGPU #59, hard).
# Single-head SDPA restricted to keys [i-w, i+w] clamped to [0, M);
# softmax over the window, w <= 32, d <= 128. fp32 I/O, fp64 ref
# (mirrors the CUDA harness), tol atol=rtol=2e-3. Cases mirror the
# CUDA spec: statement examples (hand-checked), M=1, w>M (clamp
# both sides), w=32 edges, odd d, d=128, moderate ([-1,1] inputs —
# the CUDA spec notes ±100 range at d=64 diverges from ANY double
# reference at cancellation cells, so moderate/perf use [-1,1]),
# reduced perf shape.
import torch


def _reference(Q, K, V, M, d, w):
    scale = 1.0 / (d ** 0.5)
    out = torch.zeros(M, d, dtype=torch.float64, device="cuda")
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    for m in range(M):
        lo = max(0, m - w)
        hi = min(M - 1, m + w)
        Qh = Qd[m]                                  # (d,)
        Kh = Kd[lo:hi + 1]                          # (nk, d)
        Vh = Vd[lo:hi + 1]
        sc = (Kh @ Qh) * scale
        P = torch.softmax(sc, dim=-1)
        out[m] = P @ Vh
    return out


def cases():
    cases = []
    # statement example 1 (w=1, M=2: both rows see both keys)
    Q = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    K = torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]], device="cuda")
    V = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]], device="cuda")
    out = torch.full((2, 4), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 4, 1))
    # statement example 2
    Q = torch.tensor([[0., 0., 0.], [0., 1., 0.]], device="cuda")
    K = torch.tensor([[1., 0., 0.], [0., 1., 0.]], device="cuda")
    V = torch.tensor([[1., 2., 3.], [5., 6., 7.]], device="cuda")
    out = torch.full((2, 3), 777.0, device="cuda")
    cases.append((Q, K, V, out, 2, 3, 1))
    g = torch.Generator(device="cuda").manual_seed(59)
    def ud(shape):
        return torch.rand(shape, device="cuda", generator=g) * 200 - 100
    def ud1(shape):
        return torch.rand(shape, device="cuda", generator=g) * 2 - 1
    # M=1 (window clamps to the single key)
    M, d, w = 1, 8, 4
    Q, K, V = ud((M, d)), ud((M, d)), ud((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # window larger than M (clamp both sides)
    M, d, w = 4, 8, 32
    Q, K, V = ud((M, d)), ud((M, d)), ud((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # max window at edges (asymmetric clamped windows)
    M, d, w = 100, 16, 32
    Q, K, V = ud((M, d)), ud((M, d)), ud((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # odd d
    M, d, w = 16, 7, 3
    Q, K, V = ud((M, d)), ud((M, d)), ud((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # d=128
    M, d, w = 16, 128, 32
    Q, K, V = ud((M, d)), ud((M, d)), ud((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # moderate: [-1,1] inputs (see header note)
    M, d, w = 512, 64, 16
    Q, K, V = ud1((M, d)), ud1((M, d)), ud1((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    # perf shape (reduced to M=1024)
    M, d, w = 1024, 128, 32
    Q, K, V = ud1((M, d)), ud1((M, d)), ud1((M, d))
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d, w))
    return cases


def check(args):
    Q, K, V, out, M, d, w = args
    ref = _reference(Q, K, V, M, d, w)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
