# Interleave arrays (LeetGPU #63) — pure PyTorch (no custom CUDA) on the GB10.
# output[0::2] = A; output[1::2] = B — strided writes into the caller's buffer.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, n: int):
    out[0::2] = a
    out[1::2] = b
