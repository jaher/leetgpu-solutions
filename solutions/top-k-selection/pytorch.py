# Top-K selection (LeetGPU #29) — pure PyTorch on the GB10.
# torch.topk is a native selection kernel (radix-select internally);
# copy into the out buffer.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int, k: int):
    out.copy_(torch.topk(inp, k, largest=True).values)
