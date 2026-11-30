# Phase-2 spec: moe-expert-weight-gradient (LeetGPU #155, medium).
# Grouped-GEMM backward: dW[g] = X[s:e]^T @ dY[s:e] for
# s = group_offsets[g], e = group_offsets[g+1]; empty group → zeros.
# dW (G, K, N) every element written. fp64 reference, tol 1e-3.
# Cases: the statement example (hand-checked), G=1, all-empty
# except one, empty middle groups, single-row groups, moderate
# perf-like shape.
import torch


def _reference(X, dY, offs, dW, G, M, K, N):
    Xd = X.double()
    dYd = dY.double()
    out = torch.zeros(G, K, N, dtype=torch.float64, device=X.device)
    for g in range(G):
        s = int(offs[g])
        e = int(offs[g + 1])
        out[g] = Xd[s:e].t() @ dYd[s:e]
    return out


def _case(X, dY, offs, dW, G, M, K, N):
    return (X, dY, offs, dW, G, M, K, N)


def cases():
    cases = []
    # statement example
    X = torch.tensor([[1., 2.], [3., -1.], [0., 4.]], device="cuda")
    dY = torch.tensor([[1., 0.], [2., 1.], [-1., 3.]], device="cuda")
    offs = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device="cuda")
    cases.append(_case(X, dY, offs,
                       torch.full((3, 2, 2), 777.0, device="cuda"), 3, 3, 2, 2))
    g = torch.Generator(device="cuda").manual_seed(155)
    # G=1 full
    G, M, K, N = 1, 16, 8, 8
    X = torch.randn(M, K, device="cuda", generator=g)
    dY = torch.randn(M, N, device="cuda", generator=g)
    offs = torch.tensor([0, M], dtype=torch.int32, device="cuda")
    cases.append(_case(X, dY, offs, torch.full((G, K, N), 777.0,
                       device="cuda"), G, M, K, N))
    # only first group non-empty
    G, M, K, N = 4, 12, 4, 4
    X = torch.randn(M, K, device="cuda", generator=g)
    dY = torch.randn(M, N, device="cuda", generator=g)
    offs = torch.tensor([0, M, M, M, M], dtype=torch.int32, device="cuda")
    cases.append(_case(X, dY, offs, torch.full((G, K, N), 777.0,
                       device="cuda"), G, M, K, N))
    # empty middle groups + single-row groups
    G, M, K, N = 5, 8, 4, 4
    offs = torch.tensor([0, 3, 3, 4, 4, 8], dtype=torch.int32, device="cuda")
    cases.append(_case(X[:M], dY[:M], offs, torch.full((G, K, N), 777.0,
                       device="cuda"), G, M, K, N))
    # moderate perf-like
    G, M, K, N = 8, 256, 32, 32
    X = torch.randn(M, K, device="cuda", generator=g)
    dY = torch.randn(M, N, device="cuda", generator=g)
    # skewed loads
    counts = torch.tensor([100, 2, 80, 0, 40, 10, 24, 0])
    offs = torch.zeros(G + 1, dtype=torch.int32, device="cuda")
    offs[1:] = torch.cumsum(counts, 0).to(torch.int32)
    cases.append(_case(X, dY, offs, torch.full((G, K, N), 777.0,
                       device="cuda"), G, M, K, N))
    return cases


def check(args):
    X, dY, offs, dW, G, M, K, N = args
    want = _reference(X, dY, offs, dW, G, M, K, N)
    got = dW.double()
    ok = torch.allclose(got, want, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
