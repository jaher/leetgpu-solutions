# Phase-2 spec: all-pairs-shortest-paths (LeetGPU #73, hard).
# Floyd-Warshall on an N×N row-major fp32 matrix, +inf = no edge,
# diagonal 0, no negative cycles; k steps in order 0..N-1.
# d[i][j] = min(d[i][j], d[i][k] + d[k][j]). fp64 sequential
# reference (mirrors the CUDA harness), tol 1e-3 + 1e-4 rel, inf
# mismatch = hard fail. Cases mirror the CUDA spec: statement
# example (4-vertex chain), single vertex, negative-weight DAG,
# dense non-negative, sparse chain, moderate, reduced perf shape.
import torch

INF = float("inf")


def _reference(dist, N):
    ref = dist.double().clone()
    ref[torch.isinf(ref)] = INF
    for k in range(N):
        dik = ref[:, k:k + 1]                    # (N, 1)
        dkj = ref[k:k + 1, :]                    # (1, N)
        cand = dik + dkj                         # broadcast (N, N)
        ref = torch.minimum(ref, cand)
    return ref


def cases():
    cases = []
    # statement example: 4-vertex chain
    d = torch.tensor([
        [0., 5., INF, 10.],
        [INF, 0., 3., INF],
        [INF, INF, 0., 1.],
        [INF, INF, INF, 0.]], device="cuda")
    out = torch.full((4, 4), 777.0, device="cuda")
    cases.append((d, out, 4))
    # single vertex
    d = torch.tensor([[0.]], device="cuda")
    out = torch.full((1, 1), 777.0, device="cuda")
    cases.append((d, out, 1))
    g = torch.Generator(device="cuda").manual_seed(73)
    # negative-weight DAG (no cycles — provably no negative cycles)
    N = 64
    d = torch.full((N, N), INF, device="cuda")
    w = torch.rand(N, N, device="cuda", generator=g) * 15 - 5
    tri = torch.triu(torch.ones(N, N, dtype=torch.bool, device="cuda"), 1)
    keep = torch.rand(N, N, device="cuda", generator=g) >= 1.0 / 3
    d[tri & keep] = w[tri & keep]
    d.fill_diagonal_(0.0)
    out = torch.full((N, N), 777.0, device="cuda")
    cases.append((d, out, N))
    # dense non-negative
    N = 64
    d = torch.full((N, N), INF, device="cuda")
    w = torch.rand(N, N, device="cuda", generator=g) * 10
    keep = torch.rand(N, N, device="cuda", generator=g) >= 1.0 / 3
    d[keep] = w[keep]
    d.fill_diagonal_(0.0)
    out = torch.full((N, N), 777.0, device="cuda")
    cases.append((d, out, N))
    # sparse chain with back edges and skips
    N = 128
    d = torch.full((N, N), INF, device="cuda")
    w = torch.rand(N, N, device="cuda", generator=g) * 3.5 + 0.5
    fwd = torch.diag(torch.ones(N - 1, device="cuda"), 1).bool()
    d[fwd] = w[fwd]
    back = torch.diag(torch.ones(N - 1, device="cuda"), -1).bool() & \
        (torch.rand(N, N, device="cuda", generator=g) < 0.25)
    d[back] = w[back]
    ii = torch.randint(0, N, (20,), device="cuda", generator=g)
    jj = torch.randint(0, N, (20,), device="cuda", generator=g)
    for a, b in zip(ii.cpu().tolist(), jj.cpu().tolist()):
        if a != b:
            d[a, b] = w[a, b]
    d.fill_diagonal_(0.0)
    out = torch.full((N, N), 777.0, device="cuda")
    cases.append((d, out, N))
    # moderate dense 256
    N = 256
    d = torch.rand(N, N, device="cuda", generator=g) * 8
    d.fill_diagonal_(0.0)
    out = torch.full((N, N), 777.0, device="cuda")
    cases.append((d, out, N))
    # perf shape (reduced to N=512 dense)
    N = 512
    d = torch.rand(N, N, device="cuda", generator=g) * 8
    d.fill_diagonal_(0.0)
    out = torch.full((N, N), 777.0, device="cuda")
    cases.append((d, out, N))
    return cases


def check(args):
    dist, out, N = args
    ref = _reference(dist, N)
    got = out.float()
    r = ref.float()
    both_inf = torch.isinf(r) & torch.isinf(got)
    one_inf = torch.isinf(r) ^ torch.isinf(got)
    finite = ~torch.isinf(r) & ~torch.isinf(got)
    ok_finite = finite & (torch.abs(got - r) <= 1e-3 + 1e-4 * torch.abs(r))
    return bool((both_inf | ~one_inf | ok_finite)[finite | both_inf].all()) \
        if False else bool((both_inf | ok_finite).all()) and not bool(one_inf.any())
