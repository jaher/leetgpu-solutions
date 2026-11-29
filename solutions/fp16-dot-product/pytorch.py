# FP16 dot product (LeetGPU #58) — pure PyTorch on the GB10.
# fp32 upcast (reference numerics), fp16 write-back.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, result: torch.Tensor, n: int):
    result[0] = torch.dot(a.float(), b.float()).half()
