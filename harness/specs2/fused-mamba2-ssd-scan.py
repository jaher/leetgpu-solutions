# Phase-2 spec: fused-mamba2-ssd-scan (LeetGPU #154, hard).
# Mamba-2 SSD prefill scan, fused: per (b, h) the state S (head_dim x
# state_dim) starts at zero and each step t does
#   delta = softplus(dt + dt_bias[h]);  decay = exp(A[h] * delta)
#   S = decay * S + delta * x_t (outer product with B_t)
#   y_t = (S @ C_t + D[h] * x_t) * silu(z_t)
# decay BEFORE the update; the new token's own update is in its
# output; head h reads group g = h // (H/G). fp64 reference (stable
# softplus: max(u,0) + log1p(exp(-|u|))), tol 2e-3 (the chunked/seq
# fp32 forms share rounding). Cases: the statement example
# (hand-checked), tiny multi-head, dt-extreme (+30, A=-16 and -0.01),
# seq=256 moderate, perf-like shape.
import torch


def _reference(x, dt, dtb, A, B, C, Dv, z, batch, seq_len, H, P, G, N):
    xd = x.double().view(batch, seq_len, H, P)
    zdt = dt.double().view(batch, seq_len, H)
    dtbd = dtb.double().view(H)
    Ad = A.double().view(H)
    Bd = B.double().view(batch, seq_len, G, N)
    Cd = C.double().view(batch, seq_len, G, N)
    Dd = Dv.double().view(H)
    zd = z.double().view(batch, seq_len, H, P)
    out = torch.zeros(batch, seq_len, H, P, dtype=torch.float64,
                      device=x.device)
    for b in range(batch):
        for h in range(H):
            g = h // (H // G)
            S = torch.zeros(P, N, dtype=torch.float64, device=x.device)
            for t in range(seq_len):
                u = zdt[b, t, h] + dtbd[h]
                delta = torch.log1p(torch.exp(u)) if u < 30 else u
                decay = torch.exp(Ad[h] * delta)
                S = S * decay + delta * torch.outer(xd[b, t, h],
                                                    Bd[b, t, g])
                acc = S @ Cd[b, t, g] + Dd[h] * xd[b, t, h]
                zv = zd[b, t, h]
                silu = zv / (1.0 + torch.exp(-zv))
                out[b, t, h] = acc * silu
    return out


def _case(x, dt, dtb, A, B, C, Dv, z, batch, seq_len, H, P, G, N):
    y = torch.full((batch, seq_len, H, P), 777.0, device="cuda")
    return (x, dt, dtb, A, B, C, Dv, z, y, batch, seq_len, H, P, G, N)


def _rand_case(b, seq, H, P, G, N, g):
    x = torch.randn(b, seq, H, P, device="cuda", generator=g)
    dt = torch.rand(b, seq, H, device="cuda", generator=g) * 10 - 5
    z = torch.randn(b, seq, H, P, device="cuda", generator=g)
    dtb = torch.rand(H, device="cuda", generator=g) * 10 - 5
    A = -0.1 - torch.rand(H, device="cuda", generator=g) * 15.9
    Dv = torch.randn(H, device="cuda", generator=g)
    B = torch.randn(b, seq, G, N, device="cuda", generator=g)
    C = torch.randn(b, seq, G, N, device="cuda", generator=g)
    return _case(x, dt, dtb, A, B, C, Dv, z, b, seq, H, P, G, N)


def cases():
    g = torch.Generator(device="cuda").manual_seed(154)
    cases = []
    # statement example (hand-checked y values)
    x = torch.tensor([[[[1., 2.], [0., -1.], [2., 0.]]]], device="cuda")
    dt = torch.zeros(1, 3, 1, device="cuda")
    dtb = torch.tensor([0.0], device="cuda")
    A = torch.tensor([-1.0], device="cuda")
    Dv = torch.tensor([0.5], device="cuda")
    B = torch.tensor([[[[1., 0.], [0., 1.], [1., 1.]]]], device="cuda")
    C = torch.tensor([[[[1., 0.], [1., 1.], [0., 1.]]]], device="cuda")
    z = torch.ones(1, 3, 1, 2, device="cuda")
    cases.append(_case(x, dt, dtb, A, B, C, Dv, z, 1, 3, 1, 2, 1, 2))
    # tiny multi-head/groups
    cases.append(_rand_case(2, 5, 4, 3, 2, 4, g))
    # dt-extreme: +30 with A = -16 and -0.01
    x = torch.randn(1, 4, 2, 2, device="cuda", generator=g)
    dt = torch.full((1, 4, 2), 30.0, device="cuda")
    z = torch.randn(1, 4, 2, 2, device="cuda", generator=g)
    dtb = torch.zeros(2, device="cuda")
    A = torch.tensor([-16.0, -0.01], device="cuda")
    Dv = torch.randn(2, device="cuda", generator=g)
    B = torch.randn(1, 4, 1, 2, device="cuda", generator=g)
    C = torch.randn(1, 4, 1, 2, device="cuda", generator=g)
    cases.append(_case(x, dt, dtb, A, B, C, Dv, z, 1, 4, 2, 2, 1, 2))
    # seq=256 moderate
    cases.append(_rand_case(2, 256, 8, 16, 2, 32, g))
    # perf-like (scaled: seq=1024, H=16, P=32, G=4, N=64)
    cases.append(_rand_case(2, 1024, 16, 32, 4, 64, g))
    return cases


def check(args):
    x, dt, dtb, A, B, C, Dv, z, y, batch, seq_len, H, P, G, N = args
    want = _reference(x, dt, dtb, A, B, C, Dv, z, batch, seq_len, H, P,
                      G, N)
    got = y.double()
    ok = torch.allclose(got, want, atol=2e-3, rtol=2e-3) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
