# GEMM (LeetGPU #22) — pure PyTorch (no custom CUDA) on the GB10.
# C = alpha*(A@B) + beta*C_in in fp16 with fp32 accumulate via .float()
# views; matmul on fp16 inputs uses tensor cores with fp16-out — the
# fp32-upcast path matches the reference exactly.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          m: int, n: int, k: int, alpha: float, beta: float):
    res = alpha * (a.float() @ b.float()) + beta * c.float()
    c.copy_(res.half())
