# Simple inference (LeetGPU #41) — pure PyTorch (no custom CUDA) on the GB10.
# output = model(input) for an nn.Linear; F.linear has no out=, so copy_.
import torch


def solve(inp: torch.Tensor, model, out: torch.Tensor):
    with torch.no_grad():
        out.copy_(model(inp))
