# Multi-Head Latent Attention decode (LeetGPU #114, hard) — PyTorch.
# Weight-absorbed MLA: q̃_h = q_nope_h·W_UK_h; scores = q̃·c + q_pe·k_pe
# over √(d+rope); softmax; o_h = (Σ a_t c_t)·W_UV_h. The cache is never
# materialized into per-head keys — the absorption is the point.
# fp64 chain, fp32 I/O.
import torch


def solve(q, kv_cache, W_UK, W_UV, output, num_heads, seq_len,
          kv_lora_rank, head_dim, rope_dim):
    H, S, rank, d, rope = num_heads, seq_len, kv_lora_rank, head_dim, rope_dim
    qd = q.double()
    kv = kv_cache.double()
    c = kv[:, :rank]                                   # (S, rank)
    kpe = kv[:, rank:]                                 # (S, rope)
    qtil = torch.einsum("hd,hdr->hr", qd[:, :d], W_UK.double())
    scores = (torch.einsum("hr,sr->hs", qtil, c) +
              torch.einsum("ho,so->hs", qd[:, d:], kpe)) / ((d + rope) ** 0.5)
    a = torch.softmax(scores, dim=-1)
    latent = a @ c                                     # (H, rank)
    output.copy_(torch.einsum("hr,hrd->hd", latent, W_UV.double()).float())
