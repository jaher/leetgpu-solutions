# Phase-2 spec: linear-attention (LeetGPU #56, hard).
# O = phi(Q)(phi(K)^T V) / (phi(Q) · sum_j phi(K_j)), phi = ELU+1
# elementwise (x+1 if x>0 else exp(x)). The associativity trick: KV
# (d×d) and ksum (d) computed once, each query row is a matvec+dot —
# O(M d^2). fp32 I/O, fp64 ref (mirrors the CUDA harness), tol
# atol=rtol=2e-3. Cases mirror the CUDA spec: statement examples,
# M=1, negative-dominant K (exp branch), full-range extremes
# ([-100,100]), odd d, d=128, moderate, reduced perf shape.
import torch


def _phi(x):
    return torch.where(x > 0, x + 1.0, torch.exp(x))


def _reference(Q, K, V, M, d):
    Qp = _phi(Q.double())
    Kp = _phi(K.double())
    Vd = V.double()
    KV = Kp.t() @ Vd                         # (d, d)
    ksum = Kp.sum(dim=0)                     # (d,)
    den = Qp @ ksum                          # (M,)
    num = Qp @ KV                            # (M, d)
    return num / den[:, None]


def cases():
    cases = []
    # statement example 1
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
    g = torch.Generator(device="cuda").manual_seed(56)
    # M=1 (values in [-100, 100] like the CUDA ud rng)
    M, d = 1, 8
    Q = (torch.rand(M, d, device="cuda", generator=g) * 200 - 100)
    K = (torch.rand(M, d, device="cuda", generator=g) * 200 - 100)
    V = (torch.rand(M, d, device="cuda", generator=g) * 200 - 100)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # negative-dominant K (phi -> exp branch, values near 0)
    M, d = 32, 16
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = -torch.rand(M, d, device="cuda", generator=g) - 0.5
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # full-range extremes
    M, d = 64, 32
    Q = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    K = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    V = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # odd d
    M, d = 8, 7
    Q = torch.randn(M, d, device="cuda", generator=g)
    K = torch.randn(M, d, device="cuda", generator=g)
    V = torch.randn(M, d, device="cuda", generator=g)
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # d=128
    M, d = 32, 128
    Q = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    K = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    V = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # moderate M=512
    M, d = 512, 64
    Q = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    K = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    V = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    # perf shape (reduced to M=2048)
    M, d = 2048, 128
    Q = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    K = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    V = torch.rand(M, d, device="cuda", generator=g) * 200 - 100
    out = torch.full((M, d), 777.0, device="cuda")
    cases.append((Q, K, V, out, M, d))
    return cases


def check(args):
    Q, K, V, out, M, d = args
    ref = _reference(Q, K, V, M, d)
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
