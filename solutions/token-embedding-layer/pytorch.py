# Token embedding layer (LeetGPU #106) — pure PyTorch on the GB10.
# Gather token+position embeddings, sum, LayerNorm (mean/var over D),
# gamma/beta affine; write into the pre-allocated output.
import torch


def solve(tok_ids, pos_ids, tok_e, pos_e, gamma, beta, out,
          b, t, v, p, d, eps):
    summed = tok_e[tok_ids.long()] + pos_e[pos_ids.long()].unsqueeze(0)
    mean = summed.mean(dim=-1, keepdim=True)
    var = summed.var(dim=-1, keepdim=True, unbiased=False)
    out.copy_((summed - mean) * torch.rsqrt(var + eps) * gamma + beta)
