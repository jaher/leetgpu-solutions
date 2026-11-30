# Min-P Sampling (LeetGPU #104) — pure PyTorch (no custom CUDA) on the
# GB10. Stable softmax (subtract rowmax), mask e < min_p in the e
# domain, renormalize. Row sums exactly 1, masked exactly 0. Output
# via copy_.
import torch


def solve(logits: torch.Tensor, probs: torch.Tensor, min_p: float,
          B: int, V: int):
    m = logits.max(dim=1, keepdim=True).values
    e = torch.exp(logits - m)
    e = torch.where(e < min_p, torch.zeros_like(e), e)
    probs.copy_(e / e.sum(dim=1, keepdim=True))
