# Phase-2 spec: layer-norm-backward (LeetGPU #144, medium).
# LayerNorm backward with SAVED mean/rstd (not recomputed):
#   xhat = (x - mean_i) * rstd_i; g = dy * gamma
#   dx_ij = r_i (g_ij - mean_g_i - xhat_ij * mean_gxhat_i)
#     where mean_g = (1/C)Σg, mean_gxhat = (1/C)Σ g·xhat
#   dgamma_j = Σ_i dy_ij xhat_ij;  dbeta_j = Σ_i dy_ij
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), N=1, C=1, zero dy, extreme x=±250, moderate
# perf-like shape.
import torch


def _reference(x, dy, gamma, mean, rstd, N, C):
    xd = x.double()
    dyd = dy.double()
    gd = gamma.double()
    md = mean.double()
    rd = rstd.double()
    xhat = (xd - md[:, None]) * rd[:, None]
    g = dyd * gd[None, :]
    mg = g.mean(dim=1)
    mgx = (g * xhat).mean(dim=1)
    dx = rd[:, None] * (g - mg[:, None] - xhat * mgx[:, None])
    dgamma = (dyd * xhat).sum(dim=0)
    dbeta = dyd.sum(dim=0)
    return dx, dgamma, dbeta


def _case(x, dy, gamma, mean, rstd, dx, dg, db, N, C):
    return (x, dy, gamma, mean, rstd, dx, dg, db, N, C)


def cases():
    cases = []
    # statement example (mean/rstd hand-computed: row0 mean 2.5,
    # var 1.25 -> rstd 0.8944; row1 mean 0, var 0.5 -> rstd 1.4142)
    x = torch.tensor([[1., 2., 3., 4.], [-1., 0., 0., 1.]], device="cuda")
    dy = torch.tensor([[1., 1., 1., 1.], [1., 0., 0., 1.]], device="cuda")
    gamma = torch.ones(4, device="cuda")
    mean = torch.tensor([2.5, 0.0], device="cuda")
    rstd = torch.tensor([0.8944271909999159, 1.4142135623730951],
                        device="cuda")
    cases.append(_case(x, dy, gamma, mean, rstd,
                       torch.full((2, 4), 777.0, device="cuda"),
                       torch.full((4,), 777.0, device="cuda"),
                       torch.full((4,), 777.0, device="cuda"), 2, 4))
    g = torch.Generator(device="cuda").manual_seed(144)
    # random with CONSISTENT mean/rstd (computed from x in fp64, like
    # the forward pass would have saved them)
    for N, C in ((1, 16), (8, 1), (4, 8), (64, 256)):
        x = torch.randn(N, C, device="cuda", generator=g) * 5
        mean = x.double().mean(dim=1).float()
        rstd = (1.0 / torch.sqrt(x.double().var(dim=1, unbiased=False) +
                                 1e-5)).float()
        dy = torch.randn(N, C, device="cuda", generator=g)
        gamma = torch.rand(C, device="cuda", generator=g) * 4 - 2
        cases.append(_case(x, dy, gamma, mean, rstd,
                           torch.full((N, C), 777.0, device="cuda"),
                           torch.full((C,), 777.0, device="cuda"),
                           torch.full((C,), 777.0, device="cuda"), N, C))
    # zero dy
    N, C = 4, 8
    x = torch.randn(N, C, device="cuda", generator=g) * 3
    mean = x.double().mean(dim=1).float()
    rstd = (1.0 / torch.sqrt(x.double().var(dim=1, unbiased=False) +
                             1e-5)).float()
    cases.append(_case(x, torch.zeros(N, C, device="cuda"),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       mean, rstd,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), N, C))
    # extreme x = ±250
    N, C = 4, 8
    x = torch.tensor([[-250., 250., -250., 250., -250., 250., -250., 250.],
                      [250., 250., 250., 250., 250., 250., 250., 250.],
                      [-250., -250., -250., -250., -250., -250., -250., -250.],
                      [0., 0., 0., 0., 0., 0., 0., 0.]], device="cuda")
    mean = x.double().mean(dim=1).float()
    rstd = (1.0 / torch.sqrt(x.double().var(dim=1, unbiased=False) +
                             1e-5)).float()
    cases.append(_case(x, torch.randn(N, C, device="cuda", generator=g),
                       torch.rand(C, device="cuda", generator=g) * 4 - 2,
                       mean, rstd,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"),
                       torch.full((C,), 777.0, device="cuda"), N, C))
    return cases


def check(args):
    x, dy, gamma, mean, rstd, dx, dg, db, N, C = args
    want_dx, want_dg, want_db = _reference(x, dy, gamma, mean, rstd, N, C)
    ok = torch.allclose(dx.double(), want_dx, atol=1e-3, rtol=1e-3) and \
        torch.allclose(dg.double(), want_dg, atol=1e-3, rtol=1e-3) and \
        torch.allclose(db.double(), want_db, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(dx.double()).any() and \
        not (dx.double() == 777.0).any() and \
        not (dg.double() == 777.0).any() and \
        not (db.double() == 777.0).any()
    return bool(ok)
