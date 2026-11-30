# Differential Attention (LeetGPU #148, hard) — PyTorch.
# Per head: two causal softmax maps from the two Q/K halves;
# O[i] = Σ_{t<=i} (A1 - λh·A2) V[t, h]; output = (1-lambda_init)·
# O / sqrt(mean(O² over 2d) + 1e-5). fp64 chain (fp32+ required),
# fp32 I/O.
import torch


def solve(Q, K, V, lambdas, output, seq_len, num_heads, head_dim,
          lambda_init):
    S, H, d = seq_len, num_heads, head_dim
    Qd = Q.double().view(S, H, 2 * d)
    Kd = K.double().view(S, H, 2 * d)
    Vd = V.double().view(S, H, 2 * d)
    ld = lambdas.double()
    scale = 1.0 / (d ** 0.5)
    mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=Q.device))
    for h in range(H):
        lam = ld[h]
        s1 = (Qd[:, h, :d] @ Kd[:, h, :d].t()) * scale
        s2 = (Qd[:, h, d:] @ Kd[:, h, d:].t()) * scale
        s1 = s1.masked_fill(~mask, float("-inf"))
        s2 = s2.masked_fill(~mask, float("-inf"))
        a1 = torch.softmax(s1, dim=-1)
        a2 = torch.softmax(s2, dim=-1)
        o = (a1 - lam * a2) @ Vd[:, h]
        rms = torch.sqrt((o * o).mean(dim=-1, keepdim=True) + 1e-5)
        output.view(S, H, 2 * d)[:, h] = \
            ((1.0 - lambda_init) * o / rms).float()
