# Softmax (LeetGPU #5) — pure PyTorch (no custom CUDA) on the GB10.
# Global 1-D softmax with max-subtraction for stability; the scale op has
# no out=, so the final divide writes via out=.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    m = torch.max(inp)
    torch.exp(inp - m, out=out)
    s = torch.sum(out)
    out.div_(s)
