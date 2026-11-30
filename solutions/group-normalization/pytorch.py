# Group Normalization (LeetGPU #105) — pure PyTorch (no custom CUDA) on
# the GB10. torch.nn.functional.group_norm with G groups and per-channel
# gamma/beta — exactly the problem's semantics (contiguous channel
# groups). fp32; eps passed through. Output via copy_.
import torch
import torch.nn.functional as TF


def solve(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor,
          Y: torch.Tensor, N: int, C: int, H: int, W: int, G: int,
          eps: float):
    Y.copy_(TF.group_norm(X, G, weight=gamma, bias=beta, eps=eps))
