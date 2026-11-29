# Softmax attention (LeetGPU #6) — pure PyTorch on the GB10.
# out = softmax(Q @ K^T / sqrt(d), dim=1) @ V. torch.matmul has out=
# for the final product; the softmax/scale chain materializes.
import torch


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, m: int, n: int, d: int):
    attn = torch.matmul(q, k.t()) / (d ** 0.5)
    attn = torch.softmax(attn, dim=1)
    torch.matmul(attn, v, out=out)
