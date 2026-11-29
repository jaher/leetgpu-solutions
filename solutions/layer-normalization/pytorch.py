# Layer normalization (LeetGPU #113) — pure PyTorch on the GB10.
# Rowwise mean/var (biased), normalize, gamma/beta affine.
import torch


def solve(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          out: torch.Tensor, n: int, c: int, eps: float):
    mean = inp.mean(dim=1, keepdim=True)
    var = inp.var(dim=1, keepdim=True, unbiased=False)
    out.copy_(weight * (inp - mean) / torch.sqrt(var + eps) + bias)
