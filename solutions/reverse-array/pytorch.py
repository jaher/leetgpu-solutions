# Reverse array (LeetGPU #19) — pure PyTorch (no custom CUDA) on the GB10.
# In-place reversal of a float32 array: input[:] = input.flip(0).
import torch


def solve(inp: torch.Tensor, n: int):
    inp.copy_(inp.flip(0))
