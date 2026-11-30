# Speculative Decoding Verification (LeetGPU #87) — pure PyTorch (no
# custom CUDA) on the GB10. Per sequence: walk T draft positions
# left-to-right; alpha = min(1, q(t)/p(t)); accept while u_i < alpha.
# On first rejection resample from adj = clamp(q-p, 0) normalized
# (uniform fallback) via inverse CDF with r = u[b, T]. All-accepted ->
# bonus from cumsum(target[b, T-1]) with r = u[b, T]. Vectorized over B
# with an alive mask (T <= 16); the per-sequence rejection/bonus paths
# run only on the (few) sequences that need them. Integer output —
# exact match required.
import torch


def solve(draft_tokens: torch.Tensor, draft_probs: torch.Tensor,
          target_probs: torch.Tensor, uniform_samples: torch.Tensor,
          output_tokens: torch.Tensor, B: int, T: int, V: int):
    output_tokens.zero_()
    tok = draft_tokens.long()                       # (B, T)
    ar = torch.arange(B, device="cuda")
    alive = torch.ones(B, dtype=torch.bool, device="cuda")
    first_rej = torch.full((B,), T, dtype=torch.long, device="cuda")
    for i in range(T):
        p = draft_probs[ar, i, tok[:, i]]
        q = target_probs[ar, i, tok[:, i]]
        alpha = torch.clamp(q / p, max=1.0)
        acc = alive & (uniform_samples[:, i] < alpha)
        output_tokens[acc, i] = tok[acc, i].to(torch.int32)
        newly_rej = alive & ~acc
        first_rej[newly_rej] = i
        alive = alive & acc
    # rejection resample (only sequences with first_rej < T)
    r = uniform_samples[:, T]
    rej = first_rej < T
    if rej.any():
        ri = first_rej[rej]                          # (R,) rejection positions
        rr = r[rej]                                  # (R,)
        adj = (target_probs[rej, ri] - draft_probs[rej, ri]).clamp(min=0)
        tot = adj.sum(-1)                            # (R,)
        new_tok = torch.full((rr.shape[0],), -1, dtype=torch.long, device=rr.device)
        zero_tot = tot <= 0.0
        # uniform fallback: ceil(r*V - 1) clamped to [0, V-1]
        if zero_tot.any():
            fv = torch.ceil(rr[zero_tot] * V - 1.0)
            fv = fv.clamp(0, V - 1)
            new_tok[zero_tot] = fv
        # inverse CDF: first v with cumsum(adj)[v] / total >= r
        nz = ~zero_tot
        if nz.any():
            cdf = torch.cumsum(adj[nz], dim=-1) / tot[nz][:, None]
            k = torch.searchsorted(cdf, rr[nz][:, None], right=False)[:, 0]
            new_tok[nz] = k.clamp(0, V - 1)
        rows = rej.nonzero().flatten()
        output_tokens[rows, ri.to(torch.int64)] = new_tok.to(torch.int32)
    # bonus for all-accepted sequences
    done = first_rej == T
    if done.any():
        cdf = torch.cumsum(target_probs[done, T - 1], dim=-1)
        k = torch.searchsorted(cdf, r[done][:, None], right=False)[:, 0]
        rows = done.nonzero().flatten()
        output_tokens[rows, T] = k.clamp(0, V - 1).to(torch.int32)
