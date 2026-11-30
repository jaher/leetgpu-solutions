# Phase-2 spec: sparse-matrix-dense-matmul (LeetGPU #75).
# C = A·B, A dense-stored (M,N) with zeros, B dense (N,K). Reference:
# fp64 accumulation skipping A's zeros (mirrors the harness).
# atol 5e-3 + rtol 1e-5 (compare threshold). Perf M=4096, N=2048, K=512,
# A ~67% zeros.
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(73)
    vd = lambda *shape: torch.empty(*shape, device="cuda").uniform_(-10, 10,
                                                                    generator=g)
    # statement example: A 3x4, B 4x2
    A0 = torch.tensor([[2, 0, 0, 1], [0, 3, 0, 0], [0, 0, 4, 0]],
                      dtype=torch.float32, device="cuda")
    B0 = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]],
                      dtype=torch.float32, device="cuda")
    C0 = torch.full((3, 2), 777.0, device="cuda")
    cases.append((A0, B0, C0, 3, 4, 2, 4))
    # fully dense
    m, n, k = 4, 8, 6
    cases.append((vd(m, n), vd(n, k), torch.full((m, k), 777.0,
                 device="cuda"), m, n, k, m * n))
    # 70% sparse
    m, n, k = 64, 128, 32
    A = torch.zeros(m, n, device="cuda")
    mask = torch.rand(m, n, device="cuda", generator=g) < 0.3
    A[mask] = vd(m, n)[mask]
    cases.append((A, vd(n, k), torch.full((m, k), 777.0, device="cuda"),
                  m, n, k, int(mask.sum().item())))
    # all-zero A
    m, n, k = 3, 5, 4
    cases.append((torch.zeros(m, n, device="cuda"), vd(n, k),
                  torch.full((m, k), 777.0, device="cuda"), m, n, k, 0))
    # odd sizes
    m, n, k = 5, 7, 3
    A = torch.zeros(m, n, device="cuda")
    mask = torch.rand(m, n, device="cuda", generator=g) < 0.4
    A[mask] = vd(m, n)[mask]
    cases.append((A, vd(n, k), torch.full((m, k), 777.0, device="cuda"),
                  m, n, k, int(mask.sum().item())))
    return cases


def check(args):
    A, B, C, m, n, k, nnz = args
    Ad = A.double()
    Bd = B.double()
    # zero-skipping fp64 reference (mirror the harness; zeros contribute 0)
    ref = (Ad @ Bd)
    diff = (C - ref.float()).abs()
    tol = 5e-3 + 1e-5 * ref.float().abs()
    return bool((diff <= tol).all().item())
