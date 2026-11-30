# Sliding window self-attention (LeetGPU #59, hard) — PyTorch on the
# GB10. Single-head SDPA restricted to keys [i-w, i+w] clamped to
# [0, M). Loop per row: slice the clamped window, fp64 softmax over
# the (<= 2w+1)-key scores, weighted value sum. Windows are at most
# 65 keys, so the per-row loop is trivially cheap vs the (M, M)
# full-attention matrix; downcast once at the end.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, d: int, window_size: int):
    scale = 1.0 / (d ** 0.5)
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    out = torch.zeros(M, d, dtype=torch.float64, device="cuda")
    for m in range(M):
        lo = max(0, m - window_size)
        hi = min(M - 1, m + window_size)
        sc = (Kd[lo:hi + 1] @ Qd[m]) * scale
        P = torch.softmax(sc, dim=-1)
        out[m] = P @ Vd[lo:hi + 1]
    output.copy_(out.float())
