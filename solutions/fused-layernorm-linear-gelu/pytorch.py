# Fused LayerNorm Linear GELU (LeetGPU #131, medium) — PyTorch.
# LN (biased var) → linear+bias → exact erf GELU. fp64 chain, fp32 I/O.
import math
import torch


def solve(x, W, gamma, beta, bias, y, eps, M, K, N):
    xd = x.double()
    mu = xd.mean(dim=1, keepdim=True)
    var = ((xd - mu) ** 2).mean(dim=1, keepdim=True)
    xhat = (xd - mu) / torch.sqrt(var + eps) * gamma.double() + beta.double()
    h = xhat @ W.double() + bias.double()
    y.copy_((h * 0.5 * (1.0 + torch.erf(h / math.sqrt(2.0)))).float())
