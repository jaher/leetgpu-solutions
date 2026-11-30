# Grouped GEMM (LeetGPU #99) — pure PyTorch (no custom CUDA) on the
# GB10. Per contiguous group: C[s:e] = A[s:e] @ B[g] (B (G, K, N) NOT
# transposed). Empty groups skipped. Output via copy_.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, group_offsets: torch.Tensor,
          c: torch.Tensor, G: int, M_total: int, K: int, N: int):
    ol = group_offsets.tolist()
    for g in range(G):
        s, e = ol[g], ol[g + 1]
        if e > s:
            c[s:e] = a[s:e] @ b[g]
