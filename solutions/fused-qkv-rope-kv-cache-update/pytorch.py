# Fused QKV Projection with RoPE and KV Cache Update (LeetGPU #115,
# medium) — PyTorch. Decode step: qkv = x @ W_qkv; split into q/k/v
# heads; rotate-half RoPE from cos_sin_cache[positions[b]] applied to
# q (-> Q_out) and k (-> K_cache[b,h,pos]); v scattered unrotated.
# Other cache slots untouched. fp64 chain, fp32 I/O.
import torch


def solve(x, W_qkv, cos_sin_cache, positions, K_cache, V_cache, Q_out,
          B, d_model, H_q, H_kv, D, S_max):
    qkv = x.double() @ W_qkv.double()
    N = (H_q + 2 * H_kv) * D
    q = qkv[:, :H_q * D].view(B, H_q, D)
    k = qkv[:, H_q * D:(H_q + H_kv) * D].view(B, H_kv, D)
    v = qkv[:, (H_q + H_kv) * D:N].view(B, H_kv, D)
    half = D // 2
    p = positions.long()
    c = cos_sin_cache.double()[p, :half]                 # (B, half)
    s = cos_sin_cache.double()[p, half:]

    def rope(t):
        t1 = t[..., :half]
        t2 = t[..., half:]
        o1 = t1 * c[:, None, :] - t2 * s[:, None, :]
        o2 = t2 * c[:, None, :] + t1 * s[:, None, :]
        return torch.cat([o1, o2], dim=-1)

    Q_out.copy_(rope(q).float())
    Kr = rope(k)
    for b in range(B):
        K_cache[b, :, p[b], :] = Kr[b].float()
        V_cache[b, :, p[b], :] = v[b].float()
