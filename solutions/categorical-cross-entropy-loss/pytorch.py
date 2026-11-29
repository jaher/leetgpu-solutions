# Categorical cross-entropy loss (LeetGPU #25) — pure PyTorch on the GB10.
# Per-row stable log-sum-exp minus the true logit, averaged over rows.
import torch


def solve(logits: torch.Tensor, true_labels: torch.Tensor,
          loss: torch.Tensor, n: int, c: int):
    m = torch.max(logits, dim=1).values
    lse = m + torch.log(torch.sum(torch.exp(logits - m[:, None]), dim=1))
    true_logit = torch.gather(logits, 1, true_labels[:, None].long())[:, 0]
    loss[0] = torch.sum(lse - true_logit) / n
