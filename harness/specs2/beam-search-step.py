# Phase-2 spec: beam-search-step (LeetGPU #98, medium).
# Per batch: top-K over K*V candidates cand[k,v] = beam_scores[k] +
# token_logprobs[k,v], sorted DESCENDING; parent = flat_idx // V,
# token = flat_idx % V. Scores fp32 (tol 1e-4 vs fp64 ref), indices
# exact (all candidate scores distinct in test data — no tie-breaking).
# Perf B=16 K=8 V=50000.
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(98)
    specs = [(2, 1, 8), (3, 2, 2), (2, 4, 8), (4, 8, 128),
             (8, 4, 255), (2, 8, 1003), (4, 4, 10000), (16, 8, 20000)]
    for B, K, V in specs:
        s = torch.empty(B, K, device="cuda").uniform_(-5, 5, generator=g)
        l = torch.empty(B, K, V, device="cuda").uniform_(-10, 0, generator=g)
        nb = torch.full((B, K), 777.0, device="cuda")
        pb = torch.full((B, K), -1, device="cuda", dtype=torch.int32)
        nt = torch.full((B, K), -1, device="cuda", dtype=torch.int32)
        cases.append((s, l, nb, pb, nt, B, K, V))
    return cases


def check(args):
    s, l, nb, pb, nt, B, K, V = args
    cand = s.double().unsqueeze(-1) + l.double()   # (B, K, V)
    flat = cand.view(B, K * V)
    vals, idx = torch.sort(flat, dim=1, descending=True, stable=True)
    ref_s = vals[:, :K]
    ref_p = (idx[:, :K] // V).int()
    ref_t = (idx[:, :K] % V).int()
    ok_s = torch.allclose(nb, ref_s.float(), atol=1e-4, rtol=1e-4)
    ok_p = bool((pb == ref_p).all())
    ok_t = bool((nt == ref_t).all())
    return ok_s and ok_p and ok_t
