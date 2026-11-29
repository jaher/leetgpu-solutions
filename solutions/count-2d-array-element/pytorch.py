# Count 2D array element (LeetGPU #44) — pure PyTorch (no custom CUDA) on
# the GB10. (x == K).sum() — exact integer reduction; output via fill_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int):
    out.fill_(int((inp == k).sum().item()))
