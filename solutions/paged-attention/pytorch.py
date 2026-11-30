# Paged KV-Cache Attention (LeetGPU #86) — pure PyTorch (no custom CUDA)
# on the GB10. Decode attention: gather each sequence's K/V via the
# block table (physical blocks indexed per logical block), then
# softmax(Q·K^T/sqrt(D)) @ V per (seq, head) over ALL context positions.
# fp32 einsum; output via copy_.
import torch


def solve(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
          block_table: torch.Tensor, context_lens: torch.Tensor,
          output: torch.Tensor, batch_size: int, num_heads: int,
          head_dim: int, block_size: int, max_blocks_per_seq: int):
    scale = 1.0 / (head_dim ** 0.5)
    B = block_size
    for s in range(batch_size):
        L = int(context_lens[s])
        nb = (L + B - 1) // B
        idx = block_table[s, :nb].long()                     # physical blocks
        kk = k_cache[idx].reshape(-1, num_heads, head_dim)[:L].float()
        vv = v_cache[idx].reshape(-1, num_heads, head_dim)[:L].float()
        sc = torch.einsum('hd,lhd->hl', q[s], kk) * scale
        p = torch.softmax(sc, dim=-1)
        output[s] = torch.einsum('hl,lhd->hd', p, vv).float()
