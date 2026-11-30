# Causal Depthwise Conv1d (LeetGPU #90) — pure PyTorch (no custom CUDA)
# on the GB10. Harness convention: out[b,l,d] = bias[d] + sum_k w[d,k]
# * x[b, l+k-(K-1), d] — F.conv1d with left-pad K-1, groups=D, the
# UNflipped weight (verified against the CUDA harness reference; the
# doc's example uses the opposite kernel order). Channels-last via
# permute. Output via copy_.
import torch
import torch.nn.functional as TF


def solve(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          output: torch.Tensor, B: int, L: int, D: int, K: int):
    xp = TF.pad(x.permute(0, 2, 1), (K - 1, 0))          # (B, D, L+K-1)
    y = TF.conv1d(xp, weight.reshape(D, 1, K), bias=bias, groups=D)
    output.copy_(y.permute(0, 2, 1))
