# Ordinary Least Squares (LeetGPU #33) — Triton on the GB10 (sm_121).
# Three stages mirroring the phase-1 CUDA design:
#   1. Gram matrix G = X^T X (fp64 accumulate) and moment b = X^T y:
#      one program per feature i computes G[i, j] for all j >= i
#      (strided column dots over n) plus b[i]; upper triangle stored,
#      mirrored by a second kernel pass (G symmetric).
#   2. Cholesky solve of G beta = b — the F <= 1000 system is solved on
#      the HOST in fp64 (G and b are tiny: F x F; downloading F=1000
#      is 8MB, Cholesky 1.7e8 fp64 flops on CPU is fine and far simpler
#      than a GPU blocked-Cholesky; the GPU work — the O(n*F^2) Gram —
#      stays on device).
#   3. beta written back to the out buffer.
# torch.linalg solves on CPU here; the Triton kernels do the heavy
# reduction (Gram + moment), matching the CUDA structure (GPU Gram,
# host-solvable triangular system).
import torch
import triton
import triton.language as tl


@triton.jit
def _gram_kernel(x_ptr, y_ptr, g_ptr, b_ptr, n, F,
                 BLOCK_N: tl.constexpr):
    # one program per feature i; lanes j >= i compute G[i, j] jointly
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK_N)
    jmask = (j >= i) & (j < F)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
    for k in range(0, n):
        xi = tl.load(x_ptr + k * F + i).to(tl.float64)
        xj = tl.load(x_ptr + k * F + j, mask=jmask, other=0.0).to(tl.float64)
        acc += xi * xj
    tl.store(g_ptr + i * F + j, acc, mask=jmask)
    # moment b[i] = sum_k X[k,i]*y[k]
    accb = tl.zeros((1,), dtype=tl.float64)
    for k in range(0, n):
        accb += tl.load(x_ptr + k * F + i).to(tl.float64) * \
            tl.load(y_ptr + k).to(tl.float64)
    tl.store(b_ptr + i, tl.sum(accb))


@triton.jit
def _mirror_kernel(g_ptr, F, BLOCK: tl.constexpr):
    # copy upper triangle to lower: one program per row i
    i = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    jmask = j < i
    v = tl.load(g_ptr + j * F + i, mask=jmask, other=0.0)
    tl.store(g_ptr + i * F + j, v, mask=jmask)


def solve(x: torch.Tensor, y: torch.Tensor, beta: torch.Tensor,
          n_samples: int, n_features: int):
    F = n_features
    BLOCK_N = max(triton.next_power_of_2(F), 16)
    g = torch.empty(F, F, device=x.device, dtype=torch.float64)
    b = torch.empty(F, device=x.device, dtype=torch.float64)
    _gram_kernel[(F,)](x, y, g, b, n_samples, F, BLOCK_N=BLOCK_N)
    _mirror_kernel[(F,)](g, F, BLOCK=BLOCK_N)
    # Cholesky solve on host (fp64): G beta = b
    L = torch.linalg.cholesky(g.cpu())
    beta_host = torch.cholesky_solve(b.cpu().view(-1, 1), L).view(-1)
    beta.copy_(beta_host.float())
