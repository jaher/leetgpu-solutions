# Phase-2 spec: categorical-cross-entropy-loss (LeetGPU #25).
# loss[0] = mean over rows of (log_sum_exp(row) - logit[row, true]),
# stable via max subtraction. atol=rtol=1e-5. Perf N=10000, C=1000.
import torch


def cases():
    cases = []
    fixed = [
        (torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], device="cuda"),
         torch.tensor([2, 0], device="cuda", dtype=torch.int32), 2, 3),
        (torch.tensor([[0.0, 0.0]], device="cuda"),
         torch.tensor([0], device="cuda", dtype=torch.int32), 1, 2),
        (torch.tensor([[1000.0, 1.0]], device="cuda"),
         torch.tensor([1], device="cuda", dtype=torch.int32), 1, 2),
    ]
    for lg, tl_, n, c in fixed:
        loss = torch.full((1,), 777.0, device="cuda")
        cases.append((lg, tl_, loss, n, c))
    for n, c in [(64, 32), (1024, 256), (10_000, 1000)]:
        lg = torch.empty(n, c, device="cuda").uniform_(-10, 10)
        tl_ = torch.randint(0, c, (n,), device="cuda", dtype=torch.int32)
        loss = torch.full((1,), 777.0, device="cuda")
        cases.append((lg, tl_, loss, n, c))
    return cases


def check(args):
    lg, tl_, loss, n, c = args
    m = torch.max(lg, dim=1).values
    lse = m + torch.log(torch.sum(torch.exp(lg - m[:, None]), dim=1))
    true_logit = torch.gather(lg, 1, tl_[:, None].long())[:, 0]
    ref = torch.sum(lse - true_logit) / n
    return torch.allclose(loss, ref, atol=1e-5, rtol=1e-5)
