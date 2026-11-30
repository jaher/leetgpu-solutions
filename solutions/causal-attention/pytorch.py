# Causal self-attention (LeetGPU #53, hard) — PyTorch on the GB10.
# Single-head causal SDPA: full (M, M) fp64 score matrix, tril mask
# (j > i -> -inf), rowwise softmax, @ V. Downcast once at the end.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int):
    scale = 1.0 / (d ** 0.5)
    S = Q.double() @ K.double().t() * scale
    mask = torch.tril(torch.ones(M, M, dtype=torch.bool, device="cuda"))
    S = S.masked_fill(~mask, float("-inf"))
    P = torch.softmax(S, dim=-1)
    output.copy_((P @ V.double()).float())
