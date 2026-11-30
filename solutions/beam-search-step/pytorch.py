# Beam Search Step (LeetGPU #98) — pure PyTorch (no custom CUDA) on the
# GB10. cand[b,k,v] = beam_scores[b,k] + token_logprobs[b,k,v]; per
# batch top-K by descending score; parent = idx//V, token = idx%V.
# torch.sort descending (distinct scores in test data — no tie-break
# needed; stable=True anyway per the moe-topk lesson). Outputs via
# copy_.
import torch


def solve(beam_scores: torch.Tensor, token_logprobs: torch.Tensor,
          new_beam_scores: torch.Tensor, parent_beam_indices: torch.Tensor,
          next_tokens: torch.Tensor, B: int, K: int, V: int):
    cand = (beam_scores.unsqueeze(-1) + token_logprobs).view(B, K * V)
    vals, idx = torch.sort(cand, dim=1, descending=True, stable=True)
    new_beam_scores.copy_(vals[:, :K])
    parent_beam_indices.copy_((idx[:, :K] // V).to(torch.int32))
    next_tokens.copy_((idx[:, :K] % V).to(torch.int32))
