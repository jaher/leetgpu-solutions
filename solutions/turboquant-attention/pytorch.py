# TurboQuant KV attention (LeetGPU #95, hard) — PyTorch on the GB10.
# The CUDA-harness cell formula, factorized: the key-side vectors
# stay UNROTATED — the rotation is absorbed by projecting the query —
# so scores[b,s] = sum_d codebook[K_idx[s,d]]·(Q@Pi)[b,d]
#               + (√(π/2)/D)·γ_s·sum_d signs[s,d]·(Q@S_mat)[b,d].
# fp64 throughout; downcast once at the end.
import torch


def solve(Q: torch.Tensor, K_idx: torch.Tensor, qjl_signs: torch.Tensor,
          gamma: torch.Tensor, Pi: torch.Tensor, S_mat: torch.Tensor,
          codebook: torch.Tensor, scores: torch.Tensor, B: int, S: int,
          D: int, C: int):
    scale = float((torch.pi / 2.0) ** 0.5) / D
    QP = Q.double() @ Pi.double()          # (B, D)
    QS = Q.double() @ S_mat.double()       # (B, D)
    cb = codebook.double()[K_idx.long()]   # (S, D)
    MSE = (cb * QP[None, :, :] if False else cb[None, :, :] *
           QP[:, None, :]).sum(dim=2)      # (B, S)
    RES = (qjl_signs.double()[None, :, :] * QS[:, None, :]).sum(dim=2)
    scores.copy_((MSE + scale * gamma.double()[None, :] * RES).float())
