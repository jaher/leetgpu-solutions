# Fused Gate-Up Projection with SiLU (LeetGPU #146, hard) — PyTorch.
# g = x @ W[:, :I]; u = x @ W[:, I:]; output = SiLU(g) * u.
# fp64 GEMM chain (fp32 products exceed tolerance per the statement),
# fp32 I/O.
import torch


def solve(x, W_gate_up, output, M, H, I):
    Wd = W_gate_up.double()
    xd = x.double()
    g = xd @ Wd[:, :I]
    u = xd @ Wd[:, I:]
    output.copy_((g / (1.0 + torch.exp(-g)) * u).float())
