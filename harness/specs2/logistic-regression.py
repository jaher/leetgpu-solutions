# Phase-2 spec: logistic-regression (LeetGPU #34).
# Maximize log-likelihood via Newton/IRLS: g = X^T(p-y), H = X^T W X
# (W = diag(p(1-p))), beta -= H^{-1} g until ||d||_inf < 1e-9 (cap 100).
# Reference: fp64 IRLS (mirrors cpu_lr). Tolerance 1e-2 + 1e-2 rel.
# Perf shape F=8, n=16 (tiny); stress F=128, n=4096.
import torch


def _elim_solve(H, g):
    # pivoted Gaussian elimination mirroring the CUDA harness's cpu_lr
    # (raw 0/0 -> NaN on singular systems, no exception)
    F = H.shape[0]
    A = torch.zeros(F, F + 1, dtype=torch.float64, device=H.device)
    A[:, :F] = H
    A[:, F] = g
    for col in range(F):
        piv = col + A[col:, col].abs().argmax().item()
        if piv != col:
            A[[col, piv]] = A[[piv, col]]
        for r in range(col + 1, F):
            f = A[r, col] / A[col, col]
            A[r, col:] -= f * A[col, col:]
    d = torch.zeros(F, dtype=torch.float64, device=H.device)
    for i in range(F - 1, -1, -1):
        s = A[i, F] - (A[i, i + 1:F] * d[i + 1:]).sum()
        d[i] = s / A[i, i]
    return d


def _cpu_lr(X, y, n, F):
    beta = torch.zeros(F, dtype=torch.float64, device=X.device)
    for it in range(100):
        z = X.double() @ beta
        p = torch.sigmoid(z)
        w = p * (1 - p)
        g = X.double().T @ (p - y.double())
        H = (X.double() * w[:, None]).T @ X.double()
        d = _elim_solve(H, g)
        beta = beta - d
        if d.abs().max().item() < 1e-9:
            break
    return beta


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(34)
    nd = lambda *shape: torch.randn(*shape, device="cuda", generator=g)
    sig = torch.sigmoid
    # statement example
    X0 = torch.tensor([[2.0, -1.0], [1.0, -2.0], [1.0, -2.0], [2.0, -1.0],
                       [3.0, -1.5], [3.0, -2.5], [1.5, -3.0], [2.5, -3.0]],
                      device="cuda")
    y0 = torch.tensor([1, 1, 1, 0, 0, 0, 1, 0], dtype=torch.float64,
                      device="cuda")
    cases.append((X0, y0, torch.zeros(2, device="cuda"), 8, 2))
    # single feature, single sample
    cases.append((torch.tensor([[2.0]], device="cuda"),
                  torch.tensor([1.0], dtype=torch.float64, device="cuda"),
                  torch.zeros(1, device="cuda"), 1, 1))
    # synthetic with probabilistic labels
    n, F = 512, 8
    tb = torch.tensor([1.0, -2.0, 0.5, 1.5, -0.5, 2.0, -1.0, 0.25],
                      device="cuda")
    X = nd(n, F)
    z = (X.double() * tb).sum(dim=1)
    y = (sig(z + 0.3 * nd(n).double()) > 0.5).double()
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    # F=64, n=4096 (hard labels)
    n, F = 4096, 64
    tb = nd(F)
    X = nd(n, F)
    z = (X.double() * tb).sum(dim=1)
    y = (sig(z) > 0.5).double()
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    # perf shape F=8, n=16
    n, F = 16, 8
    X = nd(n, F)
    y = (torch.rand(n, device="cuda", generator=g) > 0.5).double()
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    # stress F=128, n=4096
    n, F = 4096, 128
    tb = 0.5 * nd(F)
    X = nd(n, F)
    z = (X.double() * tb).sum(dim=1)
    y = (sig(z) > 0.5).double()
    cases.append((X, y, torch.zeros(F, device="cuda"), n, F))
    return cases


def check(args):
    X, y, beta, n, F = args
    ref = _cpu_lr(X, y, n, F).float()
    # Separable cases (e.g. n=1, y=1) drive the MLE to infinity: the fp64
    # IRLS hits w=0 at some iteration and beta goes NaN — the CUDA harness
    # passes such cases because its reference NaNs identically. Mirror that:
    # NaN == NaN counts as matching (the solution follows the same iteration
    # schedule and produces NaN at the same step).
    if torch.isnan(ref).any():
        return bool(torch.isnan(beta).all() or
                    (beta - ref).abs().le(1e-2 + 1e-2 * ref.abs().nan_to_num(0)).all())
    diff = (beta - ref).abs()
    tol = 1e-2 + 1e-2 * ref.abs()
    return bool((diff <= tol).all().item())
