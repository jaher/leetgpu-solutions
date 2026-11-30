# Phase-2 spec: grouped-query-attention (LeetGPU #80).
# Full GQA: Q (qh, S, D), K/V (kvh, S, D), groups = qh // kvh, query
# head h attends to kv head h // groups over ALL S positions (no
# causal mask). softmax(scale*QK^T) @ V. Reference fp64 (mirrors the
# harness). atol=rtol=1e-4. Perf 32/8 heads, S=512, D=128 (reduced).
import torch


def cases():
    cases = []
    specs = [(4, 1, 1, 8), (2, 1, 2, 4), (4, 2, 4, 8), (8, 2, 16, 32),
             (4, 2, 30, 32), (6, 3, 100, 32), (8, 1, 255, 64), (8, 8, 64, 32),
             (8, 2, 128, 64), (32, 8, 512, 128)]
    g = torch.Generator(device="cuda").manual_seed(10)
    for qh, kvh, s, d in specs:
        q = torch.empty(qh, s, d, device="cuda").uniform_(-2, 2, generator=g)
        k = torch.empty(kvh, s, d, device="cuda").uniform_(-2, 2, generator=g)
        v = torch.empty(kvh, s, d, device="cuda").uniform_(-2, 2, generator=g)
        o = torch.full((qh, s, d), 777.0, device="cuda")
        cases.append((q, k, v, o, qh, kvh, s, d))
    return cases


def check(args):
    q, k, v, o, qh, kvh, s, d = args
    groups = qh // kvh
    scale = 1.0 / (d ** 0.5)
    # fp64 reference per kv group (vectorized)
    qd = q.double().view(qh, s, d)
    kd = k.double().view(kvh, s, d)
    vd = v.double().view(kvh, s, d)
    # expand kv heads to query heads
    kx = kd.repeat_interleave(groups, dim=0)
    vx = vd.repeat_interleave(groups, dim=0)
    sc = torch.einsum('hsd,htd->hst', qd, kx) * scale
    p = torch.softmax(sc, dim=-1)
    ref = torch.einsum('hst,htd->hsd', p, vx)
    return torch.allclose(o, ref.float(), atol=1e-4, rtol=1e-4)
