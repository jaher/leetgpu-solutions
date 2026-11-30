# LoRA Linear (LeetGPU #85) — pure PyTorch (no custom CUDA) on the GB10.
# out = x @ W.T + lora_scale * (x @ A.T) @ B.T, weights (out, in)
# row-major (hence the .t()). fp32 matmuls (default 'highest'). The
# low-rank path is two cheap GEMMs: (batch, rank) @ (rank, d_out).
# Output via copy_.
import torch


def solve(x: torch.Tensor, w: torch.Tensor, a: torch.Tensor,
          b: torch.Tensor, output: torch.Tensor, batch: int, d_in: int,
          d_out: int, rank: int, lora_scale: float):
    base = x @ w.t()
    lora = (x @ a.t()) @ b.t()
    output.copy_(base + lora_scale * lora)
