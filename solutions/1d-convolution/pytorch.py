# 1D convolution (LeetGPU #9) — pure PyTorch (no custom CUDA) on the GB10.
# Cross-correlation, VALID padding, stride 1: F.conv1d with the input as
# (1, 1, N) and kernel as (1, 1, K).
import torch
import torch.nn.functional as F


def solve(inp: torch.Tensor, k: torch.Tensor, out: torch.Tensor,
          input_size: int, kernel_size: int):
    res = F.conv1d(inp.view(1, 1, -1), k.view(1, 1, -1))
    out.copy_(res.view(-1))
