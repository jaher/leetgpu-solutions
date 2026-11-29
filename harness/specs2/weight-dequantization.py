# Phase-2 spec: weight-dequantization (LeetGPU #64).
# Y = X * S_expanded where S tiles (TILE_SIZE x TILE_SIZE) expand over
# (M, N); tile-scale indices floor(row/TILE), floor(col/TILE).
# atol=rtol=1e-5. Perf 8192^2, TILE 128.
import torch


def cases():
    cases = []
    for m, n, ts in [(256, 256, 128), (2, 2, 1), (517, 307, 64),
                     (1000, 777, 100), (8192, 8192, 128)]:
        x = torch.randn(m, n, device="cuda")
        sr = (m + ts - 1) // ts
        sc = (n + ts - 1) // ts
        s = torch.randn(sr, sc, device="cuda")
        y = torch.full((m, n), 777.0, device="cuda")
        cases.append((x, s, y, m, n, ts))
    return cases


def check(args):
    x, s, y, m, n, ts = args
    sr = (m + ts - 1) // ts
    sc = (n + ts - 1) // ts
    ref = x * s.repeat_interleave(ts, dim=0)[:m, :].repeat_interleave(ts, dim=1)[:, :n]
    return torch.allclose(y, ref, atol=1e-5, rtol=1e-5)
