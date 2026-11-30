# Shared-Prefix Cascade Attention (LeetGPU #88) — pure PyTorch (no
# custom CUDA) on the GB10. Two-pass merge per (b, h, query block):
# prefix scores (full, softmax-stable via max) and suffix scores
# (causal tril) computed separately, then merged with the
# log-sum-exp trick: m = max(m_p, m_s); p = p_p·e^{m_p−m} ⊕ p_s·e^{m_s−m}.
# Vectorized over all queries at once. Output via copy_.
import torch


def solve(Q: torch.Tensor, K_prefix: torch.Tensor, V_prefix: torch.Tensor,
          K_suffix: torch.Tensor, V_suffix: torch.Tensor,
          output: torch.Tensor, batch_size: int, num_heads: int,
          prefix_len: int, suffix_len: int, head_dim: int):
    scale = 1.0 / (head_dim ** 0.5)
    # prefix path (shared): scores (B, H, L, P)
    if prefix_len > 0:
        sp = torch.einsum('bhld,hpd->bhlp', Q, K_prefix) * scale
        mp = sp.max(dim=-1, keepdim=True).values
        pp = torch.exp(sp - mp)                      # (B, H, L, P)
        op = torch.einsum('bhlp,hpd->bhld', pp, V_prefix)
    else:
        mp = torch.full((batch_size, num_heads, suffix_len, 1),
                        float("-inf"), device="cuda")
        pp = torch.zeros(batch_size, num_heads, suffix_len, 0, device="cuda")
        op = torch.zeros(batch_size, num_heads, suffix_len, head_dim,
                         device="cuda")
    # suffix path (causal): scores (B, H, L, L)
    ss = torch.einsum('bhld,bhud->bhlu', Q, K_suffix) * scale
    causal = torch.tril(torch.ones(suffix_len, suffix_len, dtype=torch.bool,
                                   device="cuda"))
    ss = ss.masked_fill(~causal, float("-inf"))
    ms = ss.max(dim=-1, keepdim=True).values
    ps = torch.exp(ss - ms)                          # (B, H, L, L)
    os_ = torch.einsum('bhlu,bhud->bhld', ps, V_suffix)
    # merge: m = max(m_p, m_s); out = (op·e^{mp−m} + os·e^{ms−m}) /
    # (Σpp·e^{mp−m} + Σps·e^{ms−m})
    m = torch.maximum(mp, ms)
    wp = torch.exp(mp - m)
    ws = torch.exp(ms - m)
    num = op * wp + os_ * ws
    den = pp.sum(-1, keepdim=True) * wp + ps.sum(-1, keepdim=True) * ws
    output.copy_(num / den)
