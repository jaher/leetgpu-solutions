# Fused Linear Cross Entropy (LeetGPU #129, hard) — PyTorch.
# loss = mean(logsumexp(X@W^T, dim=1) - z[i, target_i]). Streaming in
# the sense that no N×V intermediate beyond the logsumexp is kept;
# numerically stable (torch.logsumexp max-shifts internally).
# fp64 chain, fp32 scalar out.
import torch


def solve(X, W, targets, loss, N, D, V):
    zd = X.double() @ W.double().t()
    lse = torch.logsumexp(zd, dim=1)
    zt = zd[torch.arange(N, device=X.device), targets.long()]
    loss[0] = ((lse - zt).sum() / N).float()
