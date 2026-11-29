# Matrix multiplication (LeetGPU #2) — pure PyTorch (no custom CUDA) on the GB10.
# Upstream naming: C(M,K) = A(M,N) @ B(N,K); N is the contraction dim.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, m: int, n: int, k: int):
    torch.matmul(a, b, out=c)
