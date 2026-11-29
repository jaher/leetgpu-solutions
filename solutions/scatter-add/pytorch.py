# Scatter add (LeetGPU #125) — pure PyTorch (no custom CUDA) on the GB10.
# output.zero_(); index_add_ over rows (atomics internal to the library).
import torch


def solve(src: torch.Tensor, index: torch.Tensor, output: torch.Tensor,
          n: int, d: int, m: int):
    output.zero_()
    output.index_add_(0, index.long(), src)
