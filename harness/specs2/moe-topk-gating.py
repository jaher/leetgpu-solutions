# Phase-2 spec: moe-topk-gating (LeetGPU #67).
# Per row of (M,E) logits: top-k DESCENDING with STABLE ties (lower
# index first), softmax over the k values; outputs weights (M,k) and
# indices (M,k) int32. Reference mirrors the harness's stable_sort.
# tol 1e-4 weights, exact indices. Perf M=1024, E=64, k=2.
import torch


def cases():
    cases = []
    for m, e, k in [(1, 3, 1), (2, 4, 2), (3, 8, 3), (4, 16, 4),
                    (64, 64, 2), (1024, 64, 2)]:
        logits = torch.empty(m, e, device="cuda").uniform_(-5, 5)
        w = torch.full((m, k), 777.0, device="cuda")
        i = torch.zeros(m, k, dtype=torch.int32, device="cuda")
        cases.append((logits, w, i, m, e, k))
    return cases


def check(args):
    logits, w, i, m, e, k = args
    # stable descending sort: ties resolve to the lower original index
    vals, order = torch.sort(logits, dim=1, descending=True, stable=True)
    top_vals = vals[:, :k]
    top_idx = order[:, :k]
    s = torch.softmax(top_vals, dim=1)
    ok_w = torch.allclose(w, s, atol=1e-4, rtol=1e-4)
    ok_i = bool((i.int() == top_idx.int()).all().item())
    return ok_w and ok_i
