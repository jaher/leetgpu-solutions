# Softcapped Sliding Window Attention (LeetGPU #152, hard) — PyTorch.
# Gemma-2 local attention: query i of head h (KV head g = h // (Hq/
# Hkv)) attends to j in [max(0, i-w+1), i]; scores squashed by
# cap * tanh(sc / cap) (scale 1/sqrt(d) applied before the cap), then
# softmax, then weighted V. fp64 math, fp32 I/O.
import torch


def solve(Q, K, V, output, num_q_heads, num_kv_heads, seq_len, head_dim,
          window_size, softcap):
    Qd = Q.double().view(num_q_heads, seq_len, head_dim)
    Kd = K.double().view(num_kv_heads, seq_len, head_dim)
    Vd = V.double().view(num_kv_heads, seq_len, head_dim)
    scale = 1.0 / (head_dim ** 0.5)
    Hr = num_q_heads // num_kv_heads
    out = output.view(num_q_heads, seq_len, head_dim)
    for h in range(num_q_heads):
        g = h // Hr
        # scores of all (i, j) pairs with j <= i
        sc = torch.einsum('id,jd->ij', Qd[h], Kd[g]) * scale
        sc = softcap * torch.tanh(sc / softcap)
        # mask: j <= i (causal) and j >= i - w + 1 (window)
        ii = torch.arange(seq_len, device=Q.device).unsqueeze(1)
        jj = torch.arange(seq_len, device=Q.device).unsqueeze(0)
        keep = (jj <= ii) & (jj > ii - window_size)
        sc = sc.masked_fill(~keep, float('-inf'))
        ww = torch.softmax(sc, dim=1)                    # (S, S) rows=queries
        out[h] = (ww @ Vd[g]).float()
