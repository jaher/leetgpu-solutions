# FP16 batched matmul (LeetGPU #57) — pure PyTorch on the GB10.
# C[b] = A[b] @ B[b]; fp32 upcast path mirrors the reference.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          batch: int, m: int, n: int, k: int):
    c.copy_(torch.bmm(a.float(), b.float()).half())
