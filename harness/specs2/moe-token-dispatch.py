# Phase-2 spec: moe-token-dispatch (LeetGPU #91, medium).
# Scatter tokens (T, D) into per-expert buffers dispatched_x
# (E, capacity, D) grouped by expert_idx, ascending token order
# within each expert; token_counts(E). tol 1e-5 (values copied).
# Cases mirror the CUDA spec: (T, D, E, cap, seed) tuples.
import torch


def _reference(x, ei, T, D, E, cap):
    dx = torch.zeros(E, cap, D, dtype=torch.float64, device="cuda")
    tc = torch.zeros(E, dtype=torch.int64, device="cuda")
    xd = x.double()
    for e in range(E):
        sel = torch.nonzero(ei == e).flatten()      # ascending order
        cnt = sel.numel()
        tc[e] = cnt
        if cnt > 0:
            dx[e, :cnt] = xd[sel]
    return dx, tc


def cases():
    cases = []
    specs = [(4, 2, 2, 4, 1), (8, 4, 3, 8, 2), (100, 8, 4, 100, 3),
             (2048, 512, 8, 2048, 4)]
    for T, D, E, cap, seed in specs:
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.rand(T, D, device="cuda", generator=g) * 4 - 2
        ge = torch.Generator(device="cuda").manual_seed(seed + 50)
        ei = torch.randint(0, E, (T,), device="cuda", generator=ge,
                           dtype=torch.int64)
        dx = torch.full((E, cap, D), 777.0, device="cuda")
        tc = torch.full((E,), -777, dtype=torch.int64, device="cuda")
        cases.append((x, ei, dx, tc, T, D, E, cap))
    return cases


def check(args):
    x, ei, dx, tc, T, D, E, cap = args
    rdx, rtc = _reference(x, ei, T, D, E, cap)
    counts_ok = torch.equal(tc, rtc)
    # only the first token_counts[e] rows are meaningful
    vals_ok = True
    for e in range(E):
        c = int(rtc[e])
        if c > 0 and not torch.allclose(dx[e, :c].double(), rdx[e, :c],
                                        atol=1e-5, rtol=1e-5):
            vals_ok = False
    return counts_ok and vals_ok
