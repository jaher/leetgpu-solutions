# Phase-2 spec: ordinary-least-squares (LeetGPU #33).
# beta = (X^T X)^{-1} X^T y for X (n,F) full rank, F <= 1000. Reference:
# fp64 normal equations + Gaussian elimination (mirrors cpu_ols).
# Tolerance 1e-2 abs + 1e-2 rel (statement-mandated, generous since both
# sides are fp64). Perf shape F=32, n=32 (tiny).
import torch


def _cpu_ols(X, y, n, F):
    A = torch.zeros(F, F + 1, dtype=torch.float64, device=X.device)
    for i in range(F):
        for j in range(F):
            A[i, j] = (X[:, i].double() * X[:, j].double()).sum()
        A[i, F] = (X[:, i].double() * y.double()).sum()
    for col in range(F):
        piv = col + (A[col:, col].abs().argmax()).item()
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
        for r in range(col + 1, F):
            f = A[r, col] / A[col, col]
            A[r, col:] -= f * A[col, col:]
    beta = torch.zeros(F, dtype=torch.float64, device=X.device)
    for i in range(F - 1, -1, -1):
        s = A[i, F] - (A[i, i + 1:F] * beta[i + 1:]).sum()
        beta[i] = s / A[i, i]
    return beta


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(33)
    nd = lambda *shape: torch.randn(*shape, device="cuda", generator=g)
    # statement example
    X0 = torch.tensor([[-0.23, -0.23, 1.52], [0.77, -0.47, 1.58],
                       [-0.14, 0.65, 0.5], [-1.91, -1.72, 0.24],
                       [-0.46, -0.47, 0.54]], device="cuda")
    y0 = torch.tensor([83.01, 93.4, 47.33, -62.22, 13.06], device="cuda")
    b0 = torch.zeros(3, device="cuda")
    cases.append((X0, y0, b0, 5, 3))
    # F=1, n=1: beta = y/x
    cases.append((torch.tensor([[2.0]], device="cuda"),
                  torch.tensor([6.0], device="cuda"),
                  torch.zeros(1, device="cuda"), 1, 1))
    # well-conditioned with tiny noise
    n, F = 256, 8
    tb = torch.tensor([1.5, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0, -0.75],
                      device="cuda")
    X = nd(n, F)
    y = (X.double() * tb).sum(dim=1).float() + 0.01 * nd(n)
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    # F=128, n=4096 (exact y)
    n, F = 4096, 128
    X = nd(n, F)
    tb = nd(F)
    y = (X.double() * tb).sum(dim=1).float()
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    # perf shape F=32, n=32 (random y — no exact beta, reference decides)
    n, F = 32, 32
    X = nd(n, F)
    y = nd(n)
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    return cases


def check(args):
    X, y, beta, n, F = args
    ref = _cpu_ols(X, y, n, F)
    diff = (beta - ref.float()).abs()
    tol = 1e-2 + 1e-2 * ref.float().abs()
    return bool((diff <= tol).all().item())
