# MoE Top-K gating (LeetGPU #67) — pure PyTorch (no custom CUDA) on the
# GB10. Stable descending sort per row (ties -> lower index first, the
# harness's stable_sort semantics; torch.topk's CUDA tie order is NOT
# stable), take k, softmax over the k values; indices via copy_.
import torch


def solve(logits: torch.Tensor, topk_weights: torch.Tensor,
          topk_indices: torch.Tensor, m: int, e: int, k: int):
    vals, order = torch.sort(logits, dim=1, descending=True, stable=True)
    top_vals = vals[:, :k]
    topk_weights.copy_(torch.softmax(top_vals, dim=1))
    topk_indices.copy_(order[:, :k].int())
