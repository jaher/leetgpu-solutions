# Phase-2 spec: grpo-surrogate-loss (LeetGPU #109, medium).
# Per prompt b: mu_b = mean(R[b,:]), sigma_b = sqrt(mean((R-mu)^2))
# (POPULATION std), A[b,g] = (R-mu)/(sigma+1e-8) broadcast over S.
# Token: r = exp(log_pi - log_pi_old); rc = clip(r, 1-e, 1+e);
# L = min(r*A, rc*A); d = log_ref - log_pi; K = exp(d) - d - 1.
# output[0] = -mean(L - beta*K) over B*G*S. fp32 inputs, fp64 scalar
# accumulation (harness reference fp64, tol 1e-4+1e-4). Cases mirror
# the CUDA spec. Perf B=64 G=16 S=4096 (4.19M tokens).
import torch


def _reference(R, lpi, lpo, lref, eps, beta, B, G, S):
    Rd = R.double()
    mu = Rd.mean(dim=1, keepdim=True)
    var = ((Rd - mu) ** 2).mean(dim=1, keepdim=True)
    sigma = torch.sqrt(var)
    A = (Rd - mu) / (sigma + 1e-8)                    # (B, G)
    A = A[:, :, None].expand(B, G, S)
    r = torch.exp(lpi.double() - lpo.double())
    rc = r.clamp(1.0 - eps, 1.0 + eps)
    L = torch.minimum(r * A, rc * A)
    d = lref.double() - lpi.double()
    K = torch.exp(d) - d - 1.0
    return -(L - beta * K).mean()


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(109)
    # statement example: B=1 G=2 S=2 -> ~-0.17563
    R = torch.tensor([[10.0, 0.0]], device="cuda")
    lpi = torch.tensor([[[0.1, 0.2], [-0.5, -0.4]]], device="cuda")
    z = torch.zeros(1, 2, 2, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, z.clone(), z.clone(), out, 0.2, 0.01, 1, 2, 2))
    # flat rewards: sigma = 0, A = 0
    B, G, S = 2, 4, 8
    R = torch.full((B, G), 5.0, device="cuda")
    lpi = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    lpo = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    lref = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.2, 0.1, B, G, S))
    # zero beta
    B, G, S = 2, 4, 16
    R = torch.empty(B, G, device="cuda").normal_(0, 1, generator=g)
    lpi = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    lpo = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    lref = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.2, 0.0, B, G, S))
    # G=2 minimum
    B, G, S = 4, 2, 32
    R = torch.empty(B, G, device="cuda").normal_(0, 1, generator=g)
    lpi = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    lpo = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    lref = torch.empty(B, G, S, device="cuda").normal_(0, 0.3, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.1, 0.05, B, G, S))
    # logit extremes within +-16
    B, G, S = 1, 2, 8
    R = torch.tensor([[1.0, -1.0]], device="cuda")
    idx = torch.arange(B * G * S, device="cuda")
    lpi = torch.where(idx % 2 == 0, 16.0, -16.0).reshape(B, G, S)
    lpo = torch.zeros(B, G, S, device="cuda")
    lref = torch.where(idx % 4 < 2, 16.0, -16.0).reshape(B, G, S)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.2, 0.01, B, G, S))
    # moderate
    B, G, S = 8, 8, 128
    R = torch.empty(B, G, device="cuda").normal_(0, 1, generator=g)
    lpi = torch.empty(B, G, S, device="cuda").normal_(0, 0.2, generator=g)
    lpo = torch.empty(B, G, S, device="cuda").normal_(0, 0.2, generator=g)
    lref = torch.empty(B, G, S, device="cuda").normal_(0, 0.2, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.2, 0.04, B, G, S))
    # perf-lite: B=64 G=16 S=1024 (fp64 ref cost manageable; 4096 in CUDA)
    B, G, S = 64, 16, 1024
    R = torch.empty(B, G, device="cuda").normal_(0, 1, generator=g)
    lpi = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    lpo = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    lref = torch.empty(B, G, S, device="cuda").normal_(0, 1, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((R, lpi, lpo, lref, out, 0.2, 0.01, B, G, S))
    return cases


def check(args):
    R, lpi, lpo, lref, out, eps, beta, B, G, S = args
    want = _reference(R, lpi, lpo, lref, eps, beta, B, G, S)
    got = out[0]
    return bool((got - want).abs() <= 1e-4 + 1e-4 * want.abs())
