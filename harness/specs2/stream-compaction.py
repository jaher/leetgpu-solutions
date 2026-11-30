# Phase-2 spec: stream-compaction (LeetGPU #72).
# keep A[i] > 0, order-preserving, into out (pre-zeroed; only out[:k]
# written). Exact (atol=rtol=0). Perf N=50M, ~half selected.
import torch


def cases():
    cases = []
    for n, seed in [(1, 1), (2, 2), (5, 3), (1000, 4), (100000, 5)]:
        g = torch.Generator(device="cuda").manual_seed(seed)
        a = torch.empty(n, device="cuda").uniform_(-1, 1, generator=g)
        o = torch.zeros(n, device="cuda")
        cases.append((a, o, n))
    return cases


def check(args):
    a, o, n = args
    sel = a[a > 0]
    k = sel.numel()
    # out[:k] must equal the kept values in order; out[k:] stays zero
    if not torch.equal(o[:k], sel):
        return False
    if k < n and not torch.equal(o[k:], torch.zeros(n - k, device=o.device)):
        return False
    return True
