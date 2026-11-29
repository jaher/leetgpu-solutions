# Logistic regression (LeetGPU #34) — pure PyTorch (no custom CUDA) on the
# GB10. Newton/IRLS in fp64: g = X^T(p-y), H = X^T W X, beta -= H^{-1} g
# until the update norm < 1e-9 (cap 100 iters). The per-step Hessian solve
# uses pivoted elimination (mirrors the CUDA harness's cpu_lr: singular H —
# separable data — flows to NaN like the reference instead of raising, as
# torch.linalg.solve would). Output written via copy_.
import torch


def _elim_solve(H, g):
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


def solve(x: torch.Tensor, y: torch.Tensor, beta: torch.Tensor,
          n_samples: int, n_features: int):
    Xd = x.double()
    yd = y.double()
    b = torch.zeros(n_features, dtype=torch.float64, device=x.device)
    for _ in range(100):
        p = torch.sigmoid(Xd @ b)
        w = p * (1 - p)
        g = Xd.T @ (p - yd)
        H = (Xd * w[:, None]).T @ Xd
        d = _elim_solve(H, g)
        b = b - d
        if d.abs().max().item() < 1e-9:
            break
    beta.copy_(b.float())
