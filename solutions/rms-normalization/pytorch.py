# RMS normalization (LeetGPU #50) — pure PyTorch (no custom CUDA) on the GB10.
# Global 1-D RMSNorm: rms = sqrt(mean(x^2) + eps); out = gamma*x/rms + beta.
import torch


def solve(inp: torch.Tensor, gamma: float, beta: float,
          out: torch.Tensor, n: int, eps: float):
    rms = torch.sqrt(torch.mean(inp * inp) + eps)
    torch.mul(inp, gamma / rms, out=out)
    out.add_(beta)
