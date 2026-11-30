# Fused Logit Penalties (LeetGPU #121) — pure PyTorch (no custom CUDA)
# on the GB10. Build per-request seen masks and generated counts via
# scatter_add (token-list size P+G ≪ V), then apply the three
# penalties vectorized over (B, V) in the required order: repetition
# (divide positive / multiply non-positive) first, then frequency
# (scaled by count), then presence (flat on cnt>0). Padding (-1)
# filtered before indexing. Output via copy_.
import torch


def solve(logits: torch.Tensor, prompt_tokens: torch.Tensor,
          output_tokens: torch.Tensor, presence_penalty: torch.Tensor,
          frequency_penalty: torch.Tensor, repetition_penalty: torch.Tensor,
          output: torch.Tensor, B: int, V: int, P: int, G: int):
    seen = torch.zeros(B, V, dtype=torch.bool, device="cuda")
    cnt = torch.zeros(B, V, device="cuda")
    pt = prompt_tokens.long()
    gt = output_tokens.long()
    for b in range(B):
        vp = pt[b][pt[b] >= 0]
        vg = gt[b][gt[b] >= 0]
        seen[b, vp] = True
        seen[b, vg] = True
        cnt[b].scatter_add_(0, vg, torch.ones(len(vg), device="cuda"))
    ld = logits.double()
    mult = torch.where(ld > 0, 1.0 / repetition_penalty.double().unsqueeze(1),
                       repetition_penalty.double().unsqueeze(1))
    z = torch.where(seen, ld * mult, ld)
    z = z - frequency_penalty.double().unsqueeze(1) * cnt
    z = torch.where(cnt > 0, z - presence_penalty.double().unsqueeze(1), z)
    output.copy_(z.float())
