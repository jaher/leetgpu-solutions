# 2D max pooling (LeetGPU #42) — pure PyTorch (no custom CUDA) on the GB10.
# F.max_pool2d pads with -inf for OOB window positions (matching the
# harness's skip-OOB semantics), max of floats is exact. Output via copy_.
import torch
import torch.nn.functional as F


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, c: int, h: int, w: int,
          kernel_size: int, stride: int, padding: int):
    ref = F.max_pool2d(inp, kernel_size, stride, padding)
    out.copy_(ref.view_as(out))
