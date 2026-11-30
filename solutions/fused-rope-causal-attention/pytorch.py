# Fused RoPE Causal Attention (LeetGPU #153, hard) — PyTorch.
# Causal GQA with rotate-half RoPE: query i of head h (KV head
# g = h // (Hq/Hkv)) rotated with table row i, key j with row j;
# scores over the causal prefix 0..i, values NOT rotated. fp64 math;
# inputs untouched (rotations materialized in fresh tensors).
import torch


def solve(Q, K, V, cos, sin, output, num_q_heads, num_kv_heads, seq_len,
          head_dim):
    half = head_dim // 2
    Hr = num_q_heads // num_kv_heads
    Qd = Q.double().view(num_q_heads, seq_len, head_dim)
    Kd = K.double().view(num_kv_heads, seq_len, head_dim)
    Vd = V.double().view(num_kv_heads, seq_len, head_dim)
    cd = cos.double().view(seq_len, half)
    sd = sin.double().view(seq_len, half)
    scale = 1.0 / (head_dim ** 0.5)
    out = output.view(num_q_heads, seq_len, head_dim)

    def rope(X):                                  # (H, S, d) -> rotated
        x0, x1 = X[..., :half], X[..., half:]
        # tables (S, half) broadcast over the head dim
        c = cd.unsqueeze(0)
        s = sd.unsqueeze(0)
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    Qr = rope(Qd)
    Kr = rope(Kd)
    for h in range(num_q_heads):
        g = h // Hr
        sc = torch.einsum('id,jd->ij', Qr[h], Kr[g]) * scale
        ii = torch.arange(seq_len, device=Q.device).unsqueeze(1)
        jj = torch.arange(seq_len, device=Q.device).unsqueeze(0)
        sc = sc.masked_fill(jj > ii, float('-inf'))
        ww = torch.softmax(sc, dim=1)
        out[h] = (ww @ Vd[g]).float()
