# Ordinary Least Squares (LeetGPU #33) — pure PyTorch (no custom CUDA) on
# the GB10. beta = (X^T X)^{-1} X^T y via torch.linalg.lstsq (QR-based,
# more stable than normal equations; both fp64 here — the 1e-2 tolerance
# is statement-mandated and generous). Output written via copy_.
import torch


def solve(x: torch.Tensor, y: torch.Tensor, beta: torch.Tensor,
          n_samples: int, n_features: int):
    ref = torch.linalg.lstsq(x.double(), y.double()).solution
    beta.copy_(ref.float())
