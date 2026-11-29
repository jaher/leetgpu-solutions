# Row-wise argmax (LeetGPU #126) — pure PyTorch (no custom CUDA) on the GB10.
# Ties resolve to the smallest column index (the reference's where+min).
import torch


def solve(logits: torch.Tensor, output: torch.Tensor, b: int, v: int):
    row_max = logits.max(dim=1, keepdim=True).values
    cols = torch.arange(v, device=logits.device, dtype=torch.int64).expand(b, v)
    cand = torch.where(logits == row_max, cols, torch.full_like(cols, v))
    output.copy_(cand.min(dim=1).values.to(torch.int32))
