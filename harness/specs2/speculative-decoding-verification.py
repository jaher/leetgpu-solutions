# Phase-2 spec: speculative-decoding-verification (LeetGPU #87, medium).
# Per sequence b: walk draft positions i=0..T-1 left-to-right; alpha =
# min(1, q(t)/p(t)); accept if u_i < alpha (write token, continue);
# else reject: resample from adj = clamp(q-p, 0) normalized (uniform
# fallback if all-zero) via inverse CDF with r = u[b, T]; if all T
# accepted, bonus token from cumsum(target[b, T-1]) with r = u[b, T].
# output_tokens (B, T+1) int32, prefilled 0, unreached stay 0.
# INTEGER output — exact match required. Data mirrors the CUDA spec:
# sparse probs (K=64 active tokens, weights sum 1), accept-all, and
# reject-first edge cases.
import torch


def _reference(dt, dp, tp, us, B, T, V):
    out = torch.zeros(B, T + 1, dtype=torch.int32, device="cuda")
    for b in range(B):
        rejected = False
        for i in range(T):
            tok = int(dt[b, i])
            p = float(dp[b, i, tok])
            q = float(tp[b, i, tok])
            alpha = min(1.0, q / p)
            if float(us[b, i]) < alpha:
                out[b, i] = tok
            else:
                rejected = True
                adj = (tp[b, i] - dp[b, i]).clamp(min=0)
                total = float(adj.sum())
                r = float(us[b, T])
                if total > 0.0:
                    cdf = torch.cumsum(adj, 0) / total
                    new_tok = int(torch.searchsorted(cdf, torch.tensor(
                        r, device="cuda"), right=False))
                    # searchsorted gives first idx with cdf[idx] >= r
                    # (left); clamp to V-1
                    new_tok = min(new_tok, V - 1)
                else:
                    import math
                    fv = math.ceil(r * V - 1.0)
                    new_tok = 0 if fv < 0 else (V - 1 if fv > V - 1 else int(fv))
                out[b, i] = new_tok
                break
        if not rejected:
            acc = 0.0
            bonus = V - 1
            r = float(us[b, T])
            for v in range(V):
                acc += float(tp[b, T - 1, v])
                if acc >= r:
                    bonus = v
                    break
            out[b, T] = min(bonus, V - 1)
    return out


def cases():
    cases = []
    specs = [  # (B, T, V, kind, seed)
        (1, 1, 4, 2, 1), (1, 1, 4, 1, 2), (1, 2, 8, 2, 3),
        (2, 4, 8, 1, 4), (4, 4, 16, 2, 5), (4, 8, 64, 0, 10),
        (8, 8, 256, 0, 20), (4, 6, 30, 0, 30), (8, 8, 128, 1, 40),
        (16, 8, 1000, 0, 50), (1, 3, 4, 0, 7), (32, 8, 32768, 0, 60),
    ]
    for B, T, V, kind, seed in specs:
        g = torch.Generator(device="cuda").manual_seed(seed)
        K = min(64, V)
        if kind == 1:
            # accept-all: target == draft
            dp = torch.zeros(B, T, V, device="cuda")
            for b in range(B):
                for i in range(T):
                    idx = torch.randperm(V, generator=torch.Generator().manual_seed(
                        seed * 1000 + b * T + i))[:K]
                    w = torch.rand(K, device="cuda", generator=g)
                    dp[b, i, idx] = w / w.sum()
            tp = dp.clone()
            # draft token from active set
            dt = torch.zeros(B, T, dtype=torch.int32, device="cuda")
            for b in range(B):
                for i in range(T):
                    nz = dp[b, i].nonzero().flatten()
                    dt[b, i] = nz[torch.randint(0, len(nz), (1,),
                                 device="cuda", generator=g)].item()
            us = torch.rand(B, T + 1, device="cuda", generator=g)
            us[:, T] = torch.rand(B, device="cuda", generator=g)
        elif kind == 2:
            # reject-first: dense probs, pos-0 forced rejection
            dp = torch.rand(B, T, V, device="cuda", generator=g)
            dp = dp / dp.sum(-1, keepdim=True)
            tp = torch.rand(B, T, V, device="cuda", generator=g)
            tp = tp / tp.sum(-1, keepdim=True)
            dt = torch.zeros(B, T, dtype=torch.int32, device="cuda")
            for b in range(B):
                tok = int(torch.randint(0, V, (1,),
                          generator=torch.Generator().manual_seed(
                          seed * 31 + b)).item())
                dt[b, 0] = tok
                dp[b, 0] = 1.0 / V
                dp[b, 0, tok] = 0.9 / 0.9  # tiny others: renormalize below
                dp[b, 0] = torch.full((V,), 0.1 / max(V - 1, 1),
                                      device="cuda")
                dp[b, 0, tok] = 0.9
                dp[b, 0] = dp[b, 0] / dp[b, 0].sum()
                tp[b, 0] = 1.0 / V
                for i in range(1, T):
                    dt[b, i] = int(torch.randint(0, V, (1,),
                         generator=torch.Generator().manual_seed(
                         seed * 57 + b * 11 + i)).item())
            us = torch.rand(B, T + 1, device="cuda", generator=g)
            us[:, 0] = 0.99
        else:
            # mixed sparse
            dp = torch.zeros(B, T, V, device="cuda")
            tp = torch.zeros(B, T, V, device="cuda")
            for b in range(B):
                for i in range(T):
                    for mat in (dp, tp):
                        idx = torch.randperm(V, generator=torch.Generator(
                        ).manual_seed(seed * 7777 + b * 131 + i +
                                       (0 if mat is dp else 555)))[:K]
                        w = torch.rand(K, device="cuda", generator=g)
                        mat[b, i, idx] = w / w.sum()
            dt = torch.zeros(B, T, dtype=torch.int32, device="cuda")
            for b in range(B):
                for i in range(T):
                    nz = dp[b, i].nonzero().flatten()
                    dt[b, i] = nz[torch.randint(0, len(nz), (1,),
                                 device="cuda", generator=g)].item()
            us = torch.rand(B, T + 1, device="cuda", generator=g)
        out = torch.zeros(B, T + 1, dtype=torch.int32, device="cuda")
        cases.append((dt, dp, tp, us, out, B, T, V))
    # statement example verbatim: accept at pos 0, reject at pos 1,
    # resample -> [1, 3, 0, 0]
    dt = torch.tensor([[1, 2, 0]], dtype=torch.int32, device="cuda")
    dp = torch.zeros(1, 3, 4, device="cuda")
    tp = torch.zeros(1, 3, 4, device="cuda")
    dp[0, 0] = torch.tensor([0.10, 0.60, 0.20, 0.10], device="cuda")
    tp[0, 0] = torch.tensor([0.10, 0.50, 0.20, 0.20], device="cuda")
    dp[0, 1] = torch.tensor([0.10, 0.20, 0.50, 0.20], device="cuda")
    tp[0, 1] = torch.tensor([0.30, 0.20, 0.20, 0.30], device="cuda")
    dp[0, 2] = torch.tensor([0.25, 0.25, 0.25, 0.25], device="cuda")
    tp[0, 2] = torch.tensor([0.25, 0.25, 0.25, 0.25], device="cuda")
    us = torch.tensor([[0.50, 0.70, 0.30, 0.90]], device="cuda")
    out = torch.zeros(1, 4, dtype=torch.int32, device="cuda")
    cases.append((dt, dp, tp, us, out, 1, 3, 4))
    return cases


def check(args):
    dt, dp, tp, us, out, B, T, V = args
    ref = _reference(dt, dp, tp, us, B, T, V)
    return bool((out == ref).all())
