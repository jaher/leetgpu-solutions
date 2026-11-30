# Phase-2 spec: attn-w-linear-bias (LeetGPU #55).
# attn = softmax_dim1(Q·K^T/sqrt(d) + alpha*(m-n)) @ V (ALiBi-style bias
# by query-key position difference). Reference fp64 (mirrors the
# harness loop). atol=rtol=1e-3 (compare_f). Perf M=N=2048, d=1024,
# alpha=0.5.
import torch


def cases():
    cases = []
    for m, n, d, alpha in [(2, 2, 4, 0.5), (3, 4, 2, 1.0), (4, 8, 8, 0.1),
                           (64, 128, 32, 0.5), (256, 256, 256, 0.5)]:
        q = torch.empty(m, d, device="cuda").uniform_(-0.1, 0.1)
        k = torch.empty(n, d, device="cuda").uniform_(-0.1, 0.1)
        v = torch.empty(n, d, device="cuda").uniform_(-0.1, 0.1)
        o = torch.full((m, d), 777.0, device="cuda")
        cases.append((q, k, v, o, m, n, d, alpha))
    return cases


def check(args):
    q, k, v, o, m, n, d, alpha = args
    qd, kd, vd = q.double(), k.double(), v.double()
    s = qd @ kd.T / (d ** 0.5)
    mq = torch.arange(m, device=q.device, dtype=torch.float64)[:, None]
    nk = torch.arange(n, device=q.device, dtype=torch.float64)[None, :]
    s = s + alpha * (mq - nk)
    p = torch.softmax(s, dim=1)
    ref = p @ vd
    return torch.allclose(o, ref.float(), atol=1e-3, rtol=1e-3)
