# Attention with Sinks (LeetGPU #112, medium) — PyTorch.
# StreamingLLM attention: query i attends key j iff (j <= i) AND
# (j < num_sinks OR j >= i - window_size + 1). Softmax over allowed
# keys only; output = P @ V. fp32 I/O, fp64 chain (mirrors the CUDA
# reference at tol 1e-3).
import torch


def solve(Q, K, V, num_sinks, window_size, output, M, d):
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    S = Qd @ Kd.t() / (d ** 0.5)                          # (M, M)
    idx = torch.arange(M, device=Q.device)
    allowed = (idx[None, :] <= idx[:, None]) & \
        ((idx[None, :] < num_sinks) |
         (idx[None, :] >= idx[:, None] - window_size + 1))
    S = S.masked_fill(~allowed, float("-inf"))
    P = torch.softmax(S, dim=-1)
    output.copy_((P @ Vd).float())
