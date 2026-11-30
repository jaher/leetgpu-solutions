# Phase-2 spec: ssm-selective-scan (LeetGPU #94, medium).
# Mamba selective scan: per (b,d) linear recurrence over N state
# channels — h_t[n] = exp(delta*A[d,n])*h_{t-1}[n] +
# delta*B[b,t,n]*u[b,t,d]; y = sum_n C*h + skip*u. h_{-1} = 0.
# fp32 I/O, fp64 ref (mirrors the CUDA harness), tol 1e-3. Cases
# mirror the CUDA spec's (B, T, D, N, seed, kind) tuples.
import torch


def _reference(u, delta, A, B, C, skip, Bt, T, D, N):
    y = torch.zeros(Bt, T, D, dtype=torch.float64, device="cuda")
    ud, dd = u.double(), delta.double()
    Ad, Bd, Cd = A.double(), B.double(), C.double()
    sk = skip.double()
    for b in range(Bt):
        h = torch.zeros(D, N, dtype=torch.float64, device="cuda")
        for t in range(T):
            abar = torch.exp(dd[b, t].view(D, 1) * Ad)     # (D, N)
            bbar = dd[b, t].view(D, 1) * Bd[b, t][None, :]
            h = abar * h + bbar * ud[b, t].view(D, 1)
            y[b, t] = (Cd[b, t][None, :] * h).sum(dim=1) + \
                sk * ud[b, t]
    return y


def cases():
    cases = []
    specs = [
        (1, 1, 1, 4, 1, 0), (1, 2, 2, 2, 2, 0), (1, 4, 4, 4, 3, 1),
        (2, 4, 4, 4, 4, 2), (2, 16, 8, 4, 5, 0), (2, 64, 16, 8, 6, 0),
        (2, 30, 12, 4, 7, 0), (3, 100, 24, 8, 8, 0),
        (2, 128, 32, 16, 9, 0), (4, 256, 64, 16, 10, 0),
        (1, 4, 2, 2, 11, 0),
    ]
    for Bt, T, D, N, seed, kind in specs:
        g = torch.Generator(device="cuda").manual_seed(seed)
        u = torch.randn(Bt, T, D, device="cuda", generator=g)
        if kind == 1:
            u = torch.zeros_like(u)
        delta = torch.rand(Bt, T, D, device="cuda", generator=g) + 0.01
        if kind == 2:
            delta = torch.zeros_like(delta)
        A = -(torch.rand(D, N, device="cuda", generator=g) + 0.01)
        Bm = torch.randn(Bt, T, N, device="cuda", generator=g)
        Cm = torch.randn(Bt, T, N, device="cuda", generator=g)
        skip = torch.rand(D, device="cuda", generator=g)
        y = torch.full((Bt, T, D), 777.0, device="cuda")
        cases.append((u, delta, A, Bm, Cm, skip, y, Bt, T, D, N))
    return cases


def check(args):
    u, delta, A, Bm, Cm, skip, y, Bt, T, D, N = args
    ref = _reference(u, delta, A, Bm, Cm, skip, Bt, T, D, N)
    return torch.allclose(y, ref.float(), atol=1e-3, rtol=1e-3)
