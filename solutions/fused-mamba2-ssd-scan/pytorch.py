# Fused Mamba-2 SSD Scan (LeetGPU #154, hard) — PyTorch.
# Sequential scan per (b, h) with the state (P, N) as a tensor:
# delta = softplus(dt + dt_bias[h]) (stable form), decay-then-update,
# y = (S @ C_t + D[h] x_t) * silu(z_t). The (P, N) tensor ops keep the
# python loop at (batch, seq, H) iterations; inputs untouched.
import torch


def solve(x, dt, dt_bias, A, B, C, D, z, y, batch, seq_len, num_heads,
          head_dim, num_groups, state_dim):
    xd = x.double().view(batch, seq_len, num_heads, head_dim)
    dtb = dt_bias.double().view(num_heads)
    Ad = A.double().view(num_heads)
    Bd = B.double().view(batch, seq_len, num_groups, state_dim)
    Cd = C.double().view(batch, seq_len, num_groups, state_dim)
    Dd = D.double().view(num_heads)
    zd = z.double().view(batch, seq_len, num_heads, head_dim)
    dtd = dt.double().view(batch, seq_len, num_heads)
    out = y.view(batch, seq_len, num_heads, head_dim)
    for b in range(batch):
        for h in range(num_heads):
            g = h // (num_heads // num_groups)
            S = torch.zeros(head_dim, state_dim, dtype=torch.float64,
                            device=x.device)
            for t in range(seq_len):
                u = dtd[b, t, h] + dtb[h]
                # stable softplus: max(u,0) + log1p(exp(-|u|))
                au = u if u >= 0 else -u
                delta = torch.clamp(u, min=0.0) + torch.log1p(
                    torch.exp(-au))
                decay = torch.exp(Ad[h] * delta)
                S = S * decay + delta * torch.outer(
                    xd[b, t, h], Bd[b, t, g])
                acc = S @ Cd[b, t, g] + Dd[h] * xd[b, t, h]
                zv = zd[b, t, h]
                silu = zv / (1.0 + torch.exp(-zv))
                out[b, t, h] = (acc * silu).float()
