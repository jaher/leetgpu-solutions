# Count 3D array element (LeetGPU #45) — pure PyTorch (no custom CUDA) on
# the GB10. (x == P).sum() — exact integer reduction; output via fill_.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, m: int, k: int, p: int):
    out.fill_(int((inp == p).sum().item()))
