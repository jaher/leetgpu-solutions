# Phase-2 spec: integral-image (LeetGPU #77).
# Summed area table: out[i][j] = sum of in[0..i][0..j]. Reference:
# row scan then column scan (fp32, mirrors the harness). Tolerance
# scaled with table size: tol = 1e-3 * max(H,W) * (1 + |ref|*1e-6).
# Perf H=W=8192.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]], device="cuda"),
         3, 3),
        (torch.tensor([[42.0]], device="cuda"), 1, 1),
    ]
    for x, h, w in fixed:
        o = torch.full((h, w), 777.0, device="cuda")
        cases.append((x, o, h, w))
    g = torch.Generator(device="cuda").manual_seed(13)
    for h, w in [(1, 7), (7, 1), (5, 257), (257, 3), (64, 64)]:
        x = torch.empty(h, w, device="cuda").uniform_(-100, 100, generator=g)
        o = torch.full((h, w), 777.0, device="cuda")
        cases.append((x, o, h, w))
    return cases


def check(args):
    x, o, h, w = args
    # row scan then column scan in fp32 (mirrors the harness reference)
    ref = torch.cumsum(x, dim=1)
    ref = torch.cumsum(ref, dim=0)
    tol = 1e-3 * max(h, w) * (1.0 + ref.abs() * 1e-6)
    return bool(((o - ref).abs() <= tol).all().item())
