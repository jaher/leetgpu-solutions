# Gated Attention (LeetGPU #147, hard) — PyTorch.
# Causal MHA with per-head sigmoid gates: G = X @ W_g; head j =
# softmax(Q_j K_j^T/sqrt(dk) + causal) V_j; output_j = head_j ⊙ σ(G_j).
# fp64 chain (GEMM fp32+ required), fp32 I/O.
import torch


def solve(Q, K, V, X, W_g, output, M, d_model, h):
    dk = d_model // h
    G = X.double() @ W_g.double()
    mask = torch.tril(torch.ones(M, M, dtype=torch.bool, device=Q.device))
    for j in range(h):
        sl = slice(j * dk, (j + 1) * dk)
        sc = Q.double()[:, sl] @ K.double()[:, sl].t() / (dk ** 0.5)
        sc = sc.masked_fill(~mask, float("-inf"))
        head = torch.softmax(sc, dim=-1) @ V.double()[:, sl]
        output[:, sl] = (head * torch.sigmoid(G[:, sl])).float()
