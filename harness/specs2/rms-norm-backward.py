# Phase-2 spec: rms-norm-backward (LeetGPU #142, medium).
# RMSNorm backward, stats recomputed:
#   r_i = 1/sqrt(mean(x_i^2) + eps); xhat = x*r; g = dy*w
#   dx_ij = r_i (g_ij - xhat_ij * (1/C) Σ_k g_ik xhat_ik)
#   dweight_j = Σ_i dy_ij xhat_ij
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), N=1, C=1, zero dy, zero x, extreme x=±250, moderate
# perf-like shape.
import torch


def _reference(x, dy, w, eps, N, C):
    xd = x.double()
    dyd = dy.double()
    wd = w.double()
    r = 1.0 / torch.sqrt((xd * xd).mean(dim=1) + eps)      # (N,)
    xhat = xd * r[:, None]
    g = dyd * wd[None, :]
    dot = (g * xhat).sum(dim=1)                            # (N,)
    dx = r[:, None] * (g - xhat * (dot / C)[:, None])
    dweight = (dyd * xhat).sum(dim=0)
    return dx, dweight


def _case(x, dy, w, dx, dw, eps, N, C):
    return (x, dy, w, dx, dw, float(eps), N, C)


def cases():
    cases = []
    # statement example
    x = torch.tensor([[1., -1., 1., -1.], [2., 0., 0., 0.]], device="cuda")
    dy = torch.tensor([[1., 1., 1., 1.], [1., 0., 0., 1.]], device="cuda")
    w = torch.tensor([1., 2., 0.5, 1.], device="cuda")
    dx = torch.full((2, 4), 777.0, device="cuda")
    dw = torch.full((4,), 777.0, device="cuda")
    cases.append(_case(x, dy, w, dx, dw, 1e-5, 2, 4))
    g = torch.Generator(device="cuda").manual_seed(142)
    # N=1
    N, C = 1, 16
    cases.append(_case(torch.randn(N, C, device="cuda", generator=g) * 3,
                       torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-5, N, C))
    # C=1
    N, C = 8, 1
    cases.append(_case(torch.randn(N, C, device="cuda", generator=g) * 3,
                       torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-5, N, C))
    # zero dy: dx = 0, dweight = 0
    N, C = 4, 8
    cases.append(_case(torch.randn(N, C, device="cuda", generator=g) * 3,
                       torch.zeros(N, C, device="cuda"),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-5, N, C))
    # zero x: r = 1/sqrt(eps), xhat = 0 → dx = r*g, dweight = 0
    N, C = 4, 8
    cases.append(_case(torch.zeros(N, C, device="cuda"),
                       torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-5, N, C))
    # extreme x = ±250
    N, C = 4, 8
    x = torch.tensor([[-250., 250., -250., 250., -250., 250., -250., 250.],
                      [250., 250., 250., 250., 250., 250., 250., 250.],
                      [-250., -250., -250., -250., -250., -250., -250., -250.],
                      [0., 0., 0., 0., 0., 0., 0., 0.]], device="cuda")
    cases.append(_case(x, torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-6, N, C))
    # moderate perf-like
    N, C = 64, 256
    cases.append(_case(torch.randn(N, C, device="cuda", generator=g) * 5,
                       torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), 1e-5, N, C))
    return cases


def check(args):
    x, dy, w, dx, dw, eps, N, C = args
    want_dx, want_dw = _reference(x, dy, w, eps, N, C)
    ok = torch.allclose(dx.double(), want_dx, atol=1e-3, rtol=1e-3) and \
        torch.allclose(dw.double(), want_dw, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(dx.double()).any() and \
        not (dx.double() == 777.0).any() and not (dw.double() == 777.0).any()
    return bool(ok)
