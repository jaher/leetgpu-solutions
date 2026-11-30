# Multi-Head Attention (LeetGPU #12) — pure PyTorch (no custom CUDA)
# on the GB10. Per head: contiguous column slices [i*dk, (i+1)*dk) of
# Q/K/V (dk = dm/h); softmax(Q_i K_i^T / sqrt(dk)) V_i; heads
# concatenated in place into the (N, dm) output. fp32 matmuls
# (default 'highest'). Output via copy_.
import torch


def solve(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
          output: torch.Tensor, N: int, d_model: int, h: int):
    dk = d_model // h
    scale = 1.0 / (dk ** 0.5)
    Qd, Kd, Vd = Q.double(), K.double(), V.double()
    res = torch.empty(N, d_model, dtype=torch.float64, device="cuda")
    for head in range(h):
        off = head * dk
        Qh = Qd[:, off:off + dk]
        Kh = Kd[:, off:off + dk]
        Vh = Vd[:, off:off + dk]
        P = torch.softmax(Qh @ Kh.t() * scale, dim=-1)
        res[:, off:off + dk] = P @ Vh
    output.copy_(res.float())
