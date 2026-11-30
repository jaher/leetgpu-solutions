# Multi-LoRA Batched Linear (LeetGPU #133, medium) — PyTorch.
# y_t = x_t W + scale·(x_t A_a) B_a for a = adapter_ids[t] >= 0, else
# x_t W. Base GEMM batched; per-token LoRA term grouped by adapter via
# index_select so each adapter does one (n_a, K) @ (K, R) @ (R, N).
# fp64 chain, fp32 I/O.
import torch


def solve(x, W, A, B, adapter_ids, y, scale, T, K, N, R, L):
    xd = x.double()
    yd = xd @ W.double()
    ids = adapter_ids.long()
    for a in range(L):
        mask = ids == a
        if not mask.any():
            continue
        xa = xd[mask]                       # (n_a, K)
        z = (xa @ A[a].double()) @ B[a].double()
        yd[mask] += scale * z
    y.copy_(yd.float())
