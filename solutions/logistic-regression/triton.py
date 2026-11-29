# Logistic regression (LeetGPU #34) — Triton on the GB10 (sm_121).
# Newton/IRLS mirroring the phase-1 CUDA design:
#   1. _proba_kernel: p = sigmoid(X·beta), w = p(1-p) per sample (fp64).
#   2. _grad_hess_kernel: one program per feature j computes g[j] and the
#      H row H[j, :] (BLOCK_F lanes over features jj; O(n) weighted dots).
#   3. Hessian solve: host-side pivoted elimination in fp64 (mirrors the
#      CUDA harness's cpu_lr exactly — singular H flows to NaN on
#      separable data instead of raising).
#   4. beta update + convergence on host; loop until ||d||inf < 1e-9
#      (cap 100 iters).
import torch
import triton
import triton.language as tl


@triton.jit
def _proba_kernel(x_ptr, beta_ptr, p_ptr, w_ptr, n, F, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    imask = i < n
    acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
    for j in range(0, F):
        acc += tl.load(x_ptr + i * F + j, mask=imask, other=0.0).to(tl.float64) \
            * tl.load(beta_ptr + j).to(tl.float64)
    p = 1.0 / (1.0 + tl.exp(-acc))
    tl.store(p_ptr + i, p, mask=imask)
    tl.store(w_ptr + i, p * (1.0 - p), mask=imask)


@triton.jit
def _grad_hess_kernel(x_ptr, p_ptr, w_ptr, y_ptr, g_ptr, h_ptr,
                      n, F, BLOCK_F: tl.constexpr):
    # one program per feature j; lanes own H[j, jj] for all jj, lane 0 g[j]
    j = tl.program_id(0)
    jj = tl.arange(0, BLOCK_F)
    fjmask = jj < F
    gh = tl.zeros((BLOCK_F,), dtype=tl.float64)
    hh = tl.zeros((BLOCK_F,), dtype=tl.float64)
    gj = tl.zeros((1,), dtype=tl.float64)
    for i in range(0, n):
        xij = tl.load(x_ptr + i * F + j).to(tl.float64)
        w = tl.load(w_ptr + i).to(tl.float64)
        gh += xij * w * tl.load(x_ptr + i * F + jj, mask=fjmask,
                                other=0.0).to(tl.float64)
        gj += xij * (tl.load(p_ptr + i).to(tl.float64)
                     - tl.load(y_ptr + i).to(tl.float64))
    tl.store(h_ptr + j * F + jj, gh, mask=fjmask)
    tl.store(g_ptr + j, tl.sum(gj))


def _elim_solve(H, g):
    # pivoted elimination mirroring cpu_lr (0/0 -> NaN, no exception)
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
    n, F = n_samples, n_features
    BLOCK_N = 256
    BLOCK_F = max(triton.next_power_of_2(F), 16)
    dev = x.device
    b = torch.zeros(F, dtype=torch.float64, device=dev)
    p = torch.empty(n, dtype=torch.float64, device=dev)
    w = torch.empty(n, dtype=torch.float64, device=dev)
    g = torch.empty(F, dtype=torch.float64, device=dev)
    H = torch.empty(F, F, dtype=torch.float64, device=dev)
    y64 = y.double()
    for _ in range(100):
        _proba_kernel[((n + BLOCK_N - 1) // BLOCK_N,)](
            x, b, p, w, n, F, BLOCK_N=BLOCK_N, num_warps=4)
        _grad_hess_kernel[(F,)](x, p, w, y64, g, H, n, F,
                                BLOCK_F=BLOCK_F, num_warps=4)
        d = _elim_solve(H, g)
        b = b - d
        if d.abs().max().item() < 1e-9:
            break
    beta.copy_(b.float())
