# Min-P sampling (LeetGPU #104) — pure PyTorch on the GB10.
# Row-wise: shift by row max, exp, threshold at min_p, renormalize.
# The rowwise sum has out= via torch.sum? No — use the mask + div chain
# with the pre-allocated buffer as workspace.
import torch


def solve(logits: torch.Tensor, probs: torch.Tensor, min_p: float,
          b: int, v: int):
    mx = torch.max(logits, dim=-1, keepdim=True).values
    torch.exp(logits - mx, out=probs)
    probs.masked_fill_(probs < min_p, 0.0)
    denom = torch.sum(probs, dim=-1, keepdim=True)
    probs.div_(denom)
