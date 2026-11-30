# Layer Norm Backward (LeetGPU #144, medium) — PyTorch.
# LayerNorm backward with SAVED mean/rstd:
#   xhat = (x - mean_i) * rstd_i; g = dy * gamma
#   dx = r (g - mean(g) - xhat * mean(g*xhat))
#   dgamma_j = Σ_i dy_ij xhat_ij;  dbeta_j = Σ_i dy_ij
# fp64 chain, fp32 I/O.
import torch


def solve(x, dy, gamma, mean, rstd, dx, dgamma, dbeta, N, C):
    xd = x.double()
    dyd = dy.double()
    gd = gamma.double()
    xhat = (xd - mean.double()[:, None]) * rstd.double()[:, None]
    g = dyd * gd[None, :]
    mg = g.mean(dim=1)
    mgx = (g * xhat).mean(dim=1)
    dx.copy_((rstd.double()[:, None] *
              (g - mg[:, None] - xhat * mgx[:, None])).float())
    dgamma.copy_((dyd * xhat).sum(dim=0).float())
    dbeta.copy_(dyd.sum(dim=0).float())
