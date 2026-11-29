# Mean squared error (LeetGPU #27) — pure PyTorch (no custom CUDA) on the GB10.
# mse = mean((p - t)^2). The sub/mean ops have out= capable forms except
# mean; write the scalar via the item.
import torch


def solve(p: torch.Tensor, t: torch.Tensor, mse: torch.Tensor, n: int):
    d = p - t
    mse[0] = torch.mean(d * d)
