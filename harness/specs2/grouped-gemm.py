# Phase-2 spec: grouped-gemm (LeetGPU #99, medium).
# C[s:e] = A[s:e] @ B[g] per contiguous group, s=offsets[g], e=offsets[g+1].
# B is (G, K, N) — stacked per-group weights (NOT transposed). Groups may
# be empty. fp32, fp64 ref (mirrors CUDA harness), tol atol=rtol=1e-4.
# Cases mirror the CUDA spec list. Perf G=8 M=8192 K=1024 N=2048.
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(99)
    # (sizes, K, N, kind)  kind: 0 uniform, 1 zero_a, 2 all_negative
    specs = [
        ([1], 4, 4, 0), ([8], 16, 16, 0), ([3, 3], 8, 8, 1),
        ([0, 4, 0, 2, 0], 8, 8, 0), ([16, 16, 16, 16], 32, 32, 0),
        ([4, 12, 20, 8, 32, 2, 16, 6], 64, 64, 0),
        ([7, 11, 13], 33, 27, 0), ([10, 20, 30], 16, 16, 2),
        ([200, 250, 300, 180, 220, 310, 160, 280], 128, 512, 0),
        ([1, 0, 3, 0, 2, 5], 8, 8, 0),
    ]
    for sizes, K, N, kind in specs:
        M = sum(sizes)
        G = len(sizes)
        if kind == 1:
            a = torch.zeros(M, K, device="cuda")
        elif kind == 2:
            a = -torch.empty(M, K, device="cuda").uniform_(0.1, 1.0, generator=g)
        else:
            a = torch.empty(M, K, device="cuda").uniform_(-1, 1, generator=g)
        b = torch.empty(G, K, N, device="cuda").uniform_(-1, 1, generator=g)
        off = torch.tensor([0] + list(torch.tensor(sizes).cumsum(0)),
                           dtype=torch.int32, device="cuda")
        c = torch.full((M, N), 777.0, device="cuda")
        cases.append((a, b, off, c, G, M, K, N))
    return cases


def check(args):
    a, b, off, c, G, M, K, N = args
    ref = torch.empty(M, N, dtype=torch.float64, device="cuda")
    ol = off.tolist()
    for g in range(G):
        s, e = ol[g], ol[g + 1]
        if e > s:
            ref[s:e] = a[s:e].double() @ b[g].double()
    return torch.allclose(c, ref.float(), atol=1e-4, rtol=1e-4)
