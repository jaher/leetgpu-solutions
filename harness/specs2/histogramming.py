# Phase-2 spec: histogramming (LeetGPU #13).
# Count int32 values in [0, num_bins) into num_bins bins; out-of-range
# values are skipped. Histogram pre-filled with 999, exact compare.
# Perf N=50M, 256 bins.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([0, 1, 2, 1, 0], device="cuda", dtype=torch.int32), 3),
        (torch.tensor([5, -1, 3], device="cuda", dtype=torch.int32), 4),
        (torch.tensor([0] * 16, device="cuda", dtype=torch.int32), 2),
    ]
    for x, nb in fixed:
        h = torch.full((nb,), 999, device="cuda", dtype=torch.int32)
        cases.append((x, h, x.numel(), nb))
    for n, nb in [(1023, 64), (4096, 128), (50_000_000, 256)]:
        x = torch.randint(0, nb, (n,), device="cuda", dtype=torch.int32)
        # sprinkle out-of-range values
        if n <= 4096:
            x[::17] = -1
        h = torch.full((nb,), 999, device="cuda", dtype=torch.int32)
        cases.append((x, h, n, nb))
    return cases


def check(args):
    x, h, n, nb = args
    valid = x[(x >= 0) & (x < nb)]
    ref = torch.bincount(valid, minlength=nb)
    return torch.equal(h, ref)
