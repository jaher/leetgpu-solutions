# Attention with Sinks (LeetGPU #112, medium) — PyTorch.
# StreamingLLM attention: query i attends key j iff (j <= i) AND
# (j < num_sinks OR j >= i - window_size + 1). Softmax over allowed
# keys only; output = P @ V. fp32 chain (the fp64 (M, M) matmul costs
# 7.5x on the GB10 — 31.4 vs 4.2 ms at M=4096, d=128 — and lands ~8e-7
# from the fp64 reference against the 1e-3 bar).
import torch


def solve(Q, K, V, num_sinks, window_size, output, M, d):
    S = Q @ K.t() / (d ** 0.5)                            # (M, M)
    idx = torch.arange(M, device=Q.device)
    allowed = (idx[None, :] <= idx[:, None]) & \
        ((idx[None, :] < num_sinks) |
         (idx[None, :] >= idx[:, None] - window_size + 1))
    S = S.masked_fill(~allowed, float("-inf"))
    P = torch.softmax(S, dim=-1)
    output.copy_(P @ V)
