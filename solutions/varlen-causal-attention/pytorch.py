# Variable-Length Causal Attention (LeetGPU #102) — pure PyTorch (no
# custom CUDA) on the GB10. Per sequence slice [cu[s], cu[s+1]):
# standard causal attention via tril mask + softmax + @V, fp32. The
# packed layout means slices are contiguous views. Output via copy_.
import torch


def solve(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
          cu_seqlens: torch.Tensor, output: torch.Tensor, T: int, d: int,
          S: int):
    cul = cu_seqlens.tolist()
    scale = d ** 0.5
    for s in range(S):
        st, en = cul[s], cul[s + 1]
        L = en - st
        sc = (q[st:en] @ k[st:en].t()) / scale
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device="cuda"))
        sc = sc.masked_fill(~mask, float("-inf"))
        p = torch.softmax(sc, dim=-1)
        output[st:en] = p @ v[st:en]
