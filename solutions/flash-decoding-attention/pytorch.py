# Flash Decoding Attention (LeetGPU #141, hard) — PyTorch.
# Long-context decode SDPA: s = Q·K/sqrt(D) over the full cache (S is
# the softmax dim — dim 2 of (T, H, S)), output = softmax @ V.
# fp64 chain, fp32 I/O.
import torch


def solve(Q, K, V, output, T, S, H, D):
    Qd = Q.double().view(T, H, D)
    Kd = K.double().view(S, H, D)
    Vd = V.double().view(S, H, D)
    sc = torch.einsum("thd,shd->ths", Qd, Kd) / (D ** 0.5)
    w = torch.softmax(sc, dim=2)
    output.copy_(torch.einsum("ths,shd->thd", w, Vd).float())
