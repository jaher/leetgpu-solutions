# SwiGLU MLP block (LeetGPU #84) — pure PyTorch (no custom CUDA) on the
# GB10. output = (SiLU(x@W_gate) * (x@W_up)) @ W_down, weights (in, out)
# row-major. SiLU(z) = z * sigmoid(z) (z/(1+exp(-z))). fp32 matmuls
# (default 'highest'). Output via copy_.
import torch


def solve(x: torch.Tensor, w_gate: torch.Tensor, w_up: torch.Tensor,
          w_down: torch.Tensor, output: torch.Tensor, M: int, d_model: int,
          d_ffn: int):
    gate = x @ w_gate
    up = x @ w_up
    h = gate / (1.0 + torch.exp(-gate)) * up
    output.copy_(h @ w_down)
