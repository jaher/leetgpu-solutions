# Phase-2 spec: parallel-merge (LeetGPU #71).
# merge sorted A(M), B(N) into sorted C(M+N), exact. Tie rule: A first
# (ha[ia] <= hb[ib] takes A — the reference merge). Perf M=N=25M.
import torch


def _make(m, n, seed):
    import numpy as np
    state = np.uint64(seed & 0xFFFFFFFF)
    mult = np.uint64(1664525)
    inc = np.uint64(1013904223)
    ha = np.empty(m, dtype=np.float32)
    hb = np.empty(n, dtype=np.float32)
    ra = 0.0
    rb = 0.0
    for i in range(m):
        state = state * mult + inc
        ra += np.float32((int(state) >> 8) & 0xFF) / np.float32(256.0)
        ha[i] = np.float32(ra)
    for i in range(n):
        state = state * mult + inc
        rb += np.float32((int(state) >> 8) & 0xFF) / np.float32(256.0) \
            + np.float32(0.5)
        hb[i] = np.float32(rb)
    return (torch.from_numpy(ha).cuda(), torch.from_numpy(hb).cuda())


def cases():
    cases = []
    for m, n, seed in [(1, 1, 1), (2, 3, 2), (128, 256, 3), (100000, 7, 4),
                       (1_000_000, 1_000_000, 5)]:
        a, b = _make(m, n, seed)
        c = torch.empty(m + n, device="cuda")
        cases.append((a, b, c, m, n))
    return cases


def check(args):
    a, b, c, m, n = args
    # exact merge: stable argsort of the concatenation keeps A-block
    # elements before B-block elements on exact ties, matching the
    # reference merge's A-first rule (ha[ia] <= hb[ib] takes A).
    vals = torch.cat([a, b])
    order = torch.argsort(vals, stable=True)
    ref = vals[order]
    return bool(torch.equal(c, ref))
