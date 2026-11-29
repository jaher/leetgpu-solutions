# Phase-2 spec: min-p-sampling (LeetGPU #104).
# Row-wise min-p filtering: shifted exp (row max), keep exp >= min_p,
# renormalize over survivors. atol=rtol=1e-5. Perf B=64, V=128000.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 2.0, 3.0]], device="cuda"), 0.05),
        (torch.tensor([[3.0, 3.0, 1.0, -2.0]], device="cuda"), 0.5),
        (torch.tensor([[-1.0, 0.0, 1.0, 2.0, 3.0], [0.5] * 5], device="cuda"), 0.0),
    ]
    for lg, mp in fixed:
        pr = torch.full(lg.shape, 777.0, device="cuda")
        cases.append((lg, pr, mp, lg.shape[0], lg.shape[1]))
    for b, v in [(4, 16), (8, 1023), (64, 128_000)]:
        lg = torch.randn(b, v, device="cuda") * 2.0
        pr = torch.full((b, v), 777.0, device="cuda")
        cases.append((lg, pr, 0.05, b, v))
    return cases


def check(args):
    lg, pr, mp, b, v = args
    mx = torch.max(lg, dim=-1, keepdim=True).values
    es = torch.exp(lg - mx)
    keep = es >= mp
    masked = torch.where(keep, es, torch.zeros_like(es))
    ref = masked / torch.sum(masked, dim=-1, keepdim=True)
    return torch.allclose(pr, ref, atol=1e-5, rtol=1e-5)
