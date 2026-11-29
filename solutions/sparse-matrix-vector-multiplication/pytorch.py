# Sparse matrix-vector multiplication (LeetGPU #18) — pure PyTorch (no
# custom CUDA) on the GB10. A arrives as a DENSE M*N row-major buffer;
# y = A @ x. matmul TF32 is off by default in torch 2.14
# (float32_matmul_precision='highest'); the fp64 spec reference is
# TF32-free by construction. Output written via torch.mv out=.
import torch


def solve(a: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
          m: int, n: int, nnz: int):
    torch.mv(a, x, out=y)
