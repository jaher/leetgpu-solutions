# Sparse x dense matmul (LeetGPU #75) — pure PyTorch (no custom CUDA) on
# the GB10. A arrives dense-stored; torch.mm (cuBLAS, 'highest' fp32) —
# the zero-skipping reference differs from dense mm only by exact-zero
# terms, which contribute nothing. Output via copy_.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          m: int, n: int, k: int, nnz: int):
    c.copy_(a @ b)
