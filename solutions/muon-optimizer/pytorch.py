# Muon Optimizer (LeetGPU #151, medium) — PyTorch.
# V = momentum*Buf + G; X0 = V/(||V||F + 1e-7); 5 Newton-Schulz steps
# (a=3.4445, b=-4.7750, c=2.0315) on X or X^T (whichever makes the
# Gram smaller); output = X * sqrt(max(M, N)). fp64 matmuls (fp32+ per
# the statement; fp64 keeps the tolerance margin).
import math
import torch


def solve(G, Buf, output, M, N, momentum):
    V = momentum * Buf.double() + G.double()
    X = V / (V.norm() + 1e-7)
    a, b, c = 3.4445, -4.7750, 2.0315
    Xt = X.t() if M > N else X
    for _ in range(5):
        A = Xt @ Xt.t()
        B = b * A + c * (A @ A)
        Xt = a * Xt + B @ Xt
    X = Xt.t() if M > N else Xt
    output.copy_((X * math.sqrt(max(M, N))).float())
