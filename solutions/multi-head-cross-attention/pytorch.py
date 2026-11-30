# Multi-head cross-attention (LeetGPU #26, hard) — PyTorch on the
# GB10. Non-causal SDPA, Q (M,H,D) attending to K/V (N,H,D), layout
# (position, head, dim). Per head: fp64 softmax(Q K^T / sqrt(D)) V —
# the fp64 reference arithmetic; downcast once at the end. M and N
# are independent (cross-attention); no mask.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, M: int, N: int, H: int, D: int):
    scale = 1.0 / (D ** 0.5)
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    out = torch.zeros(M, H, D, dtype=torch.float64, device="cuda")
    for h in range(H):
        Qh = Qd[:, h, :]
        Kh = Kd[:, h, :]
        Vh = Vd[:, h, :]
        P = torch.softmax(Qh @ Kh.t() * scale, dim=-1)
        out[:, h, :] = P @ Vh
    output.copy_(out.float())
