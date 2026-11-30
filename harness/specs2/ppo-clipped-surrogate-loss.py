# Phase-2 spec: ppo-clipped-surrogate-loss (LeetGPU #107, medium).
# output[0] = -mean( min(r*A, clip(r, 1-eps, 1+eps)*A) ), r =
# exp(log_pi - log_pi_old). fp32 inputs; SCALAR output with fp64
# accumulation (the CUDA harness's reference is fp64 — tol 1e-4+1e-4
# on the scalar at B*S up to 4.19M needs it). Cases mirror the CUDA
# spec: statement example (0.075), zero-clip, logit-extreme (±16),
# neg-adv, moderate, perf-lite.
import torch


def _reference(adv, lpi, lpio, eps, B, S):
    ad = adv.double()
    r = torch.exp(lpi.double() - lpio.double())
    rc = r.clamp(1.0 - eps, 1.0 + eps)
    L = torch.minimum(r * ad, rc * ad)
    return -L.mean()


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(107)
    # statement example: B=1, S=4, eps=0.2 -> 0.075
    adv = torch.tensor([[1.0, -2.0, 3.0, -4.0]], device="cuda")
    lpi = torch.log(torch.tensor([[1.3, 0.7, 1.1, 0.8]], device="cuda"))
    lpio = torch.zeros(1, 4, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.2, 1, 4))
    # zero clip
    B, S = 2, 8
    adv = torch.empty(B, S, device="cuda").normal_(0, 3, generator=g)
    lpi = torch.empty(B, S, device="cuda").normal_(0, 0.5, generator=g)
    lpio = torch.zeros(B, S, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.0, B, S))
    # logit-extreme: ±16 alternating
    B, S = 1, 16
    adv = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    lpi = torch.tensor([16.0 if i % 2 == 0 else -16.0
                        for i in range(S)], device="cuda").reshape(B, S)
    lpio = torch.tensor([-16.0 if i % 2 == 0 else 16.0
                         for i in range(S)], device="cuda").reshape(B, S)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.2, B, S))
    # neg-adv
    B, S = 2, 32
    adv = torch.full((B, S), -1.0, device="cuda")
    lpi = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    lpio = torch.zeros(B, S, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.2, B, S))
    # moderate
    B, S = 8, 128
    adv = torch.empty(B, S, device="cuda").normal_(0, 3, generator=g)
    lpi = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    lpio = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.1, B, S))
    # perf-lite: 256 x 4096 (fp64 ref cost manageable; full 16384 in CUDA)
    B, S = 256, 4096
    adv = torch.empty(B, S, device="cuda").normal_(0, 3, generator=g)
    lpi = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    lpio = torch.empty(B, S, device="cuda").normal_(0, 1, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((adv, lpi, lpio, out, 0.2, B, S))
    return cases


def check(args):
    adv, lpi, lpio, out, eps, B, S = args
    want = _reference(adv, lpi, lpio, eps, B, S)
    got = out[0]
    return bool((got - want).abs() <= 1e-4 + 1e-4 * want.abs())
