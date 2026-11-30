# Phase-2 spec: fused-residual-add-layernorm (LeetGPU #143, hard).
# Fused residual add + LayerNorm with saved statistics:
#   h = x + residual (-> residual_out)
#   mu_i = mean(h_i); r_i = 1/sqrt(biased_var + eps)   (-> mean, rstd)
#   y = (h - mu)*r*gamma + beta
# fp64 reference, tol 1e-3. Cases: the statement example
# (hand-checked), N=1, C=1, constant row (var 0, r huge), large mean
# (±1000), moderate perf-like shape.
import torch


def _reference(x, residual, gamma, beta, eps, N, C):
    hd = (x.double() + residual.double())
    mu = hd.mean(dim=1)
    var = ((hd - mu[:, None]) ** 2).mean(dim=1)
    r = 1.0 / torch.sqrt(var + eps)
    y = (hd - mu[:, None]) * r[:, None] * gamma.double() + beta.double()
    return y, hd, mu, r


def _case(x, residual, gamma, beta, y, rout, mean, rstd, eps, N, C):
    return (x, residual, gamma, beta, y, rout, mean, rstd, float(eps),
            N, C)


def cases():
    cases = []
    # statement example
    x = torch.tensor([[1., 2., 3., 4.], [0., 0., 2., 2.]], device="cuda")
    res = torch.tensor([[1., 0., -1., 0.], [1., 1., -1., -1.]], device="cuda")
    gamma = torch.tensor([1., 2., 1., 0.5], device="cuda")
    beta = torch.tensor([0., 0., 1., 0.], device="cuda")
    cases.append(_case(x, res, gamma, beta,
                       torch.full((2, 4), 777.0, device="cuda"),
                       torch.full((2, 4), 777.0, device="cuda"),
                       torch.full((2,), 777.0, device="cuda"),
                       torch.full((2,), 777.0, device="cuda"), 1e-5, 2, 4))
    g = torch.Generator(device="cuda").manual_seed(143)
    for N, C in ((1, 16), (8, 1), (4, 8), (64, 256)):
        x = torch.randn(N, C, device="cuda", generator=g)
        res = torch.randn(N, C, device="cuda", generator=g)
        gamma = torch.rand(C, device="cuda", generator=g) * 4 - 2
        beta = torch.rand(C, device="cuda", generator=g) - 0.25
        cases.append(_case(x, res, gamma, beta,
                           torch.full((N, C), 777.0, device="cuda"),
                           torch.full((N, C), 777.0, device="cuda"),
                           torch.full((N,), 777.0, device="cuda"),
                           torch.full((N,), 777.0, device="cuda"), 1e-5,
                           N, C))
    # constant row (var 0 → r = 1/sqrt(eps))
    N, C = 2, 8
    x = torch.ones(N, C, device="cuda") * 3.0
    cases.append(_case(x, x.clone(), torch.rand(C, device="cuda",
                       generator=g) * 4 - 2,
                       torch.rand(C, device="cuda", generator=g) - 0.25,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((N,), 777.0, device="cuda"),
                       torch.full((N,), 777.0, device="cuda"), 1e-5, N, C))
    # large mean ±1000
    N, C = 4, 16
    x = torch.randn(N, C, device="cuda", generator=g) * 2 + 1000.0
    res = torch.randn(N, C, device="cuda", generator=g) * 2 - 1000.0
    cases.append(_case(x, res, torch.rand(C, device="cuda",
                       generator=g) * 4 - 2,
                       torch.rand(C, device="cuda", generator=g) - 0.25,
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((N, C), 777.0, device="cuda"),
                       torch.full((N,), 777.0, device="cuda"),
                       torch.full((N,), 777.0, device="cuda"), 1e-6, N, C))
    return cases


def check(args):
    x, residual, gamma, beta, y, rout, mean, rstd, eps, N, C = args
    wy, wh, wm, wr = _reference(x, residual, gamma, beta, eps, N, C)
    ok = torch.allclose(y.double(), wy, atol=1e-3, rtol=1e-3) and \
        torch.allclose(rout.double(), wh, atol=1e-3, rtol=1e-3) and \
        torch.allclose(mean.double(), wm, atol=1e-3, rtol=1e-3) and \
        torch.allclose(rstd.double(), wr, atol=1e-3, rtol=1e-3) and \
        not torch.isnan(y.double()).any() and \
        not (y.double() == 777.0).any() and \
        not (rout.double() == 777.0).any() and \
        not (mean.double() == 777.0).any() and \
        not (rstd.double() == 777.0).any()
    return bool(ok)
