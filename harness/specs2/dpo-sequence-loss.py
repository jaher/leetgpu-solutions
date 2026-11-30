# Phase-2 spec: dpo-sequence-loss (LeetGPU #108, medium).
# output[0] = mean(softplus(-z)), z = beta*(dp - dref), dp = chosen -
# rejected logps, dref = ref margins. STABLE softplus split (the CUDA
# reference): z >= 0 -> log1p(exp(-z)); z < 0 -> -z + log1p(exp(z)).
# fp32 inputs; SCALAR with fp64 accumulation (harness reference fp64,
# tol 1e-5+1e-5). Cases mirror the CUDA spec: example (0.67002),
# z=0 (log 2), z=+500 (-> 0), z=-500 (-> 500; overflows naive exp),
# ref-margins, moderate, perf-lite.
import torch


def _softplus_stable(z):
    # elementwise stable softplus (torch's softplus is already stable;
    # this mirrors the reference's split exactly)
    return torch.where(z >= 0, torch.log1p(torch.exp(-z)),
                       -z + torch.log1p(torch.exp(z)))


def _reference(clp, rlp, clr, rlr, beta, B):
    dpi = clp.double() - rlp.double()
    dref = clr.double() - rlr.double()
    z = beta * (dpi - dref)
    return _softplus_stable(z).mean()


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(108)
    # statement example: B=4, beta=0.1 -> 0.67002
    clp = torch.tensor([0.0, 1.0, -1.0, 2.0], device="cuda")
    zero4 = torch.zeros(4, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((clp, zero4.clone(), zero4.clone(), zero4.clone(), out,
                  0.1, 4))
    # z = 0 exactly: softplus(0) = log 2
    z8 = torch.zeros(8, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((z8.clone(), z8.clone(), z8.clone(), z8.clone(), out,
                  0.5, 8))
    # extreme positive z: clp = 500+i (softplus(-z) -> 0)
    clp = torch.arange(500.0, 508.0, device="cuda")
    z8 = torch.zeros(8, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((clp, z8.clone(), z8.clone(), z8.clone(), out, 1.0, 8))
    # extreme negative z: clp = -500-i (softplus(-z) -> 500; naive exp overflows)
    clp = torch.arange(-500.0, -492.0, device="cuda")
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((clp, z8.clone(), z8.clone(), z8.clone(), out, 1.0, 8))
    # ref margins nonzero
    B = 64
    clp = torch.empty(B, device="cuda").normal_(0, 1, generator=g)
    rlp = torch.empty(B, device="cuda").normal_(0, 1, generator=g)
    clr = torch.empty(B, device="cuda").normal_(0, 1, generator=g)
    rlr = torch.empty(B, device="cuda").normal_(0, 1, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((clp, rlp, clr, rlr, out, 0.1, B))
    # moderate + perf-lite: B=65536
    B = 65536
    clp = torch.empty(B, device="cuda").normal_(0, 5, generator=g)
    rlp = torch.empty(B, device="cuda").normal_(0, 5, generator=g)
    clr = torch.empty(B, device="cuda").normal_(0, 5, generator=g)
    rlr = torch.empty(B, device="cuda").normal_(0, 5, generator=g)
    out = torch.full((1,), 777.0, device="cuda")
    cases.append((clp, rlp, clr, rlr, out, 0.1, B))
    return cases


def check(args):
    clp, rlp, clr, rlr, out, beta, B = args
    want = _reference(clp, rlp, clr, rlr, beta, B)
    got = out[0]
    return bool((got - want).abs() <= 1e-5 + 1e-5 * want.abs())
