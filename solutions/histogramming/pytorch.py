# Histogramming (LeetGPU #13) — pure PyTorch (no custom CUDA) on the GB10.
# bincount over the valid (in-range) values; histogram.zero_() first.
import torch


def solve(inp: torch.Tensor, histogram: torch.Tensor, n: int, num_bins: int):
    histogram.zero_()
    valid = inp[(inp >= 0) & (inp < num_bins)]
    histogram.copy_(torch.bincount(valid, minlength=num_bins))
