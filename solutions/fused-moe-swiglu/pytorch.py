# Fused MoE SwiGLU Layer (LeetGPU #130, hard) — PyTorch.
# output[t] = Σ_k ws[t,k] * (SiLU(x[t] @ wg[e]) * (x[t] @ wu[e])) @ wdown[e]
# with e = ids[t,k]. Batched per-k: gather each expert's weight stack
# for all tokens at once (wg[ids[:, k]] → (T, H, I)), bmm the gate and
# up projections, SwiGLU, then a second bmm against the down stack and
# a weighted accumulate over k. fp32 I/O, fp64 math inside.
import torch


def solve(x, topk_ids, topk_weights, w_gate, w_up, w_down, output,
          T, H, I, E, K):
    xd = x.double()
    acc = torch.zeros(T, H, dtype=torch.float64, device=x.device)
    # token-chunked: the (chunk, H, I) weight gather must fit in
    # memory (a full (T, H, I) fp64 gather is ~47 GB at perf shape)
    CH = max(1, (1 << 24) // (H * I))
    for k in range(K):
        e = topk_ids[:, k].long()                       # (T,)
        w = topk_weights[:, k].double()
        for s in range(0, T, CH):
            sl = slice(s, min(s + CH, T))
            ec = e[sl]
            wg = w_gate.double()[ec]                    # (ch, H, I)
            wu = w_up.double()[ec]
            wd = w_down.double()[ec]                    # (ch, I, H)
            xc = xd[sl].unsqueeze(1)
            gk = torch.bmm(xc, wg).squeeze(1)           # (ch, I)
            uk = torch.bmm(xc, wu).squeeze(1)
            hid = gk / (1.0 + torch.exp(-gk)) * uk      # SiLU(g) ⊙ u
            dk = torch.bmm(hid.unsqueeze(1), wd).squeeze(1)  # (ch, H)
            acc[sl] += w[sl].unsqueeze(1) * dk
    output.copy_(acc.float())
