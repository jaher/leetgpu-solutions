# Phase-2 spec: nearest-neighbor (LeetGPU #38).
# indices[i] = argmin_{j != i} |p_i - p_j|^2 for N 3D points (flat N*3).
# EXACT integer output; ties -> lowest j. Reference: O(N^2) fp32 scan with
# strict < (mirrors the harness loop). Perf N=10000, coords [-1000,1000).
import torch


def cases():
    cases = []
    for n in [2, 3, 10, 100, 1000, 10000]:
        p = torch.empty(n * 3, device="cuda").uniform_(-1000, 1000)
        idx = torch.zeros(n, device="cuda", dtype=torch.int32)
        cases.append((p, idx, n))
    return cases


def check(args):
    p, idx, n = args
    pts = p.view(n, 3).float()
    # squared distance matrix (fp32, same arithmetic as the harness loop)
    d2 = torch.cdist(pts, pts, p=2) ** 2
    d2.fill_diagonal_(float("inf"))
    ref = d2.argmin(dim=1).to(torch.int32)
    return bool((idx == ref).all().item())
