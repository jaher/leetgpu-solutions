# Grouped Query Attention (LeetGPU #80) — pure PyTorch (no custom CUDA)
# on the GB10. Q (qh,S,D), K/V (kvh,S,D); kv heads expanded to query
# heads via repeat_interleave (h // groups mapping), full softmax
# attention (no causal mask), fp32 matmuls (default 'highest'). Output
# via copy_.
import torch


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          out: torch.Tensor, num_q_heads: int, num_kv_heads: int,
          seq_len: int, head_dim: int):
    groups = num_q_heads // num_kv_heads
    qx = q.view(num_q_heads, seq_len, head_dim)
    kx = k.view(num_kv_heads, seq_len, head_dim)
    vx = v.view(num_kv_heads, seq_len, head_dim)
    kx = kx.repeat_interleave(groups, dim=0)
    vx = vx.repeat_interleave(groups, dim=0)
    sc = torch.einsum('hsd,htd->hst', qx, kx) / (head_dim ** 0.5)
    p = torch.softmax(sc, dim=-1)
    res = torch.einsum('hst,htd->hsd', p, vx)
    out.copy_(res.view_as(out))
