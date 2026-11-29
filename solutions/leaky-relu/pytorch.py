# Leaky ReLU (LeetGPU #23) — pure PyTorch (no custom CUDA) on the GB10.
# f(x) = x if x > 0 else 0.01*x. F.leaky_relu has no out= kwarg in
# torch 2.14 (only inplace=, which mutates the INPUT — wrong contract);
# torch.where DOES accept out= and fuses the select into one kernel.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, n: int):
    torch.where(inp > 0, inp, 0.01 * inp, out=out)
