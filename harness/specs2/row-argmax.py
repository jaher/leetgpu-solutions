# Phase-2 spec: row-argmax (LeetGPU #126).
# output[b] = smallest column index of the row max (ties -> lowest index).
# Exact compare (int32 indices). Perf B=256, V=128000.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 3.0, 2.0, -1.0], [-2.0, -0.5, -0.5, -3.0]], device="cuda"), 2, 4),
        (torch.tensor([[5.0]], device="cuda"), 1, 1),
        # tie case: two equal maxima -> lowest index
        (torch.tensor([[2.0, 7.0, 7.0, 1.0]], device="cuda"), 1, 4),
    ]
    for lg, b, v in fixed:
        o = torch.full((b,), 777, device="cuda", dtype=torch.int32)
        cases.append((lg, o, b, v))
    for b, v in [(4, 16), (64, 1023), (256, 128_000)]:
        lg = torch.empty(b, v, device="cuda").uniform_(-10, 10)
        # force ties
        lg[:, ::max(1, v // 4)] = 9.5
        o = torch.full((b,), 777, device="cuda", dtype=torch.int32)
        cases.append((lg, o, b, v))
    return cases


def check(args):
    lg, o, b, v = args
    row_max = lg.max(dim=1, keepdim=True).values
    cols = torch.arange(v, device=lg.device, dtype=torch.int64).expand(b, v)
    cand = torch.where(lg == row_max, cols, torch.full_like(cols, v))
    ref = cand.min(dim=1).values.to(torch.int32)
    return torch.equal(o, ref)
