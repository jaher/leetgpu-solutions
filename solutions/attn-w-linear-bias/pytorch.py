# Attention with linear biases (LeetGPU #55) — pure PyTorch (no custom
# CUDA) on the GB10. Scores = Q@K^T/sqrt(d) + alpha*(m-n) (fp32 matmul
# with default 'highest' precision), softmax dim 1, @ V; output via
# copy_. The fp64 reference is TF32-free by construction.
import torch


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, m: int, n: int, d: int, alpha: float):
    s = q @ k.T / (d ** 0.5)
    mq = torch.arange(m, device=q.device, dtype=torch.float32)[:, None]
    nk = torch.arange(n, device=q.device, dtype=torch.float32)[None, :]
    s = s + alpha * (mq - nk)
    p = torch.softmax(s, dim=1)
    out.copy_(p @ v)
