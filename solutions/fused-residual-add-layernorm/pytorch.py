# Fused Residual Add and LayerNorm with Saved Statistics (LeetGPU #143,
# hard) — PyTorch. h = x + residual; biased-var mean/rstd saved; y =
# (h-mu)*r*gamma + beta. fp64 chain, fp32 I/O, all four outputs
# written.
import torch


def solve(x, residual, gamma, beta, y, residual_out, mean, rstd, eps,
          N, C):
    hd = x.double() + residual.double()
    mu = hd.mean(dim=1)
    var = ((hd - mu[:, None]) ** 2).mean(dim=1)
    r = 1.0 / torch.sqrt(var + eps)
    residual_out.copy_(hd.float())
    mean.copy_(mu.float())
    rstd.copy_(r.float())
    y.copy_(((hd - mu[:, None]) * r[:, None] * gamma.double() +
             beta.double()).float())
