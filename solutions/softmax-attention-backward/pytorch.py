# Softmax Attention Backward (LeetGPU #111) — pure PyTorch (no custom
# CUDA) on the GB10. P = softmax(QK^T/sqrt(d)); dV = P^T dO;
# dP = dO V^T; dS = (dP - rowsum(dP*P)) * P / sqrt(d); dQ = dS K;
# dK = dS^T Q. fp64 intermediate (matches the fp64 harness reference;
# fp32 P^T-dO over M=512 would drift past 1e-4). Outputs via copy_.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          dO: torch.Tensor, dQ: torch.Tensor, dK: torch.Tensor,
          dV: torch.Tensor, M: int, N: int, d: int):
    scale = d ** 0.5
    Qd = Q.double()
    Kd = K.double()
    Vd = V.double()
    dOd = dO.double()
    P = torch.softmax((Qd @ Kd.t()) / scale, dim=-1)
    dV.copy_((P.t() @ dOd))
    dP = dOd @ Vd.t()
    dS = (dP - (dP * P).sum(-1, keepdim=True)) * P / scale
    dQ.copy_(dS @ Kd)
    dK.copy_(dS.t() @ Qd)
