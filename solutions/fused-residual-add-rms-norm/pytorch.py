# Fused Residual Add + RMS Norm (LeetGPU #83) — pure PyTorch (no custom
# CUDA) on the GB10. z = x + residual; per-row RMS over C; scale by
# weight. Composed of out=-capable ops where possible (add, div, mul);
# the mean-of-squares reduce is a plain tensor op. Output via copy_.
import torch


def solve(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
          out: torch.Tensor, N: int, C: int, eps: float):
    z = torch.add(x, residual)
    rms = torch.sqrt(torch.mean(z * z, dim=1, keepdim=True) + eps)
    out.copy_(z.div(rms).mul(weight))
