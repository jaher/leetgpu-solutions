# MoE Expert Weight Gradient (LeetGPU #155, medium) — PyTorch.
# dW[g] = X[s:e]^T @ dY[s:e] per contiguous row group; empty group ->
# zeros. Zero-fill first (empty experts must be written as 0), fp64
# GEMMs, fp32 I/O.
import torch


def solve(X, dY, group_offsets, dW, G, M_total, K, N):
    dW.zero_()
    Xd = X.double()
    dYd = dY.double()
    for g in range(G):
        s = int(group_offsets[g])
        e = int(group_offsets[g + 1])
        if e > s:
            dW[g] = (Xd[s:e].t() @ dYd[s:e]).float()
