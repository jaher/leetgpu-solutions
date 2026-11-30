# RMS Norm Backward (LeetGPU #142, medium) — PyTorch.
# Backward of RMSNorm with recomputed stats:
#   r_i = 1/sqrt(mean(x_i^2) + eps); xhat = x*r; g = dy*w
#   dx = r * (g - xhat * (1/C) Σ_k g_ik xhat_ik)
#   dweight_j = Σ_i dy_ij xhat_ij
# fp64 chain, fp32 I/O.
import torch


def solve(x, dy, weight, dx, dweight, eps, N, C):
    xd = x.double()
    dyd = dy.double()
    wd = weight.double()
    r = 1.0 / torch.sqrt((xd * xd).mean(dim=1) + eps)
    xhat = xd * r[:, None]
    g = dyd * wd[None, :]
    dot = (g * xhat).sum(dim=1)
    dx.copy_((r[:, None] * (g - xhat * (dot / C)[:, None])).float())
    dweight.copy_((dyd * xhat).sum(dim=0).float())
