# Phase-2 spec: int8-quantized-matmul (LeetGPU #32).
# C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC, -128, 127); rint = round-half-
# to-even; the (A-zA)(B-zB) sum accumulates int32-exact. Reference exact
# in float64 (int32-valued sums fit exactly), with a +-1 level allowance
# ONLY where the fp32-scaled value sits within fp32 noise of a .5 round
# boundary (the CUDA harness's allowance). Perf M=8192, N=4096, K=2048.
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(32)
    qb = lambda *shape: torch.randint(-128, 128, shape, device="cuda",
                                      generator=g, dtype=torch.int8)
    # statement examples
    cases.append((torch.tensor([[1, 2], [3, 4]], dtype=torch.int8, device="cuda"),
                  torch.tensor([[5, 6], [7, 8]], dtype=torch.int8, device="cuda"),
                  torch.zeros(2, 2, dtype=torch.int8, device="cuda"),
                  0.1, 0.2, 0.05, 0, 0, 0, 2, 2, 2))
    cases.append((torch.tensor([[1, 2]], dtype=torch.int8, device="cuda"),
                  torch.tensor([[3], [4]], dtype=torch.int8, device="cuda"),
                  torch.zeros(1, 1, dtype=torch.int8, device="cuda"),
                  1.0, 1.0, 1.0, 1, 3, 5, 1, 1, 2))
    # half-to-even: 5/2 = 2.5 -> 2 (must NOT round to 3)
    cases.append((torch.tensor([[1, 0]], dtype=torch.int8, device="cuda"),
                  torch.tensor([[5], [0]], dtype=torch.int8, device="cuda"),
                  torch.zeros(1, 1, dtype=torch.int8, device="cuda"),
                  1.0, 1.0, 2.0, 0, 0, 0, 1, 1, 2))
    # clamp: huge scales, B (K,N) = 4x2
    cases.append((torch.tensor([[127, 127, 127, 127]], dtype=torch.int8, device="cuda"),
                  torch.tensor([[127, -128], [127, -128], [127, -128], [127, -128]],
                               dtype=torch.int8, device="cuda"),
                  torch.zeros(1, 2, dtype=torch.int8, device="cuda"),
                  100.0, 100.0, 0.001, 0, 0, 0, 1, 2, 4))
    # random with zero-points, odd dims
    for (m, n, k, sA, sB, sC, zA, zB, zC) in [
            (17, 13, 31, 0.02, 0.03, 0.05, -7, 11, 3),
            (64, 96, 128, 0.01, 0.02, 0.03, 5, -9, -2)]:
        cases.append((qb(m, k), qb(k, n),
                      torch.zeros(m, n, dtype=torch.int8, device="cuda"),
                      sA, sB, sC, zA, zB, zC, m, n, k))
    return cases


def check(args):
    A, B, C, sA, sB, sC, zA, zB, zC, m, n, k = args
    # Reference mirrors the CUDA harness exactly: int64-exact corr, then the
    # fp32 path (float)corr * (sA*sB/sC) -> rintf -> +zC -> clamp; a +-1 level
    # allowance covers the fp32-vs-int64 drift at .5 edges.
    Ad = A.double()
    Bd = B.double()
    S = Ad @ Bd                              # int32-valued, exact in fp64
    sa = Ad.sum(dim=1, keepdim=True)         # (M,1)
    sb = Bd.sum(dim=0, keepdim=True)         # (1,N)
    corr = S - zB * sa - zA * sb + zA * zB * k
    scaled32 = corr.float() * float(sA * sB / sC)
    want = (torch.round(scaled32) + zC).clamp(-128, 127)
    diff = (C.int() - want.int()).abs()
    if bool((diff == 0).all().item()):
        return True
    # +-1 allowance vs the int64-exact (fp64) reference at cells where the
    # fp32-scaled value sits within noise of a .5 rounding edge
    scaled64 = corr * (sA * sB / sC)
    want64 = (torch.round(scaled64) + zC).clamp(-128, 127)
    diff64 = (C.int() - want64.int()).abs()
    near_half = (scaled32 * 2 - torch.floor(scaled32 * 2) - 0.5).abs() < 1e-4
    allowed = near_half & (diff64 <= 1)
    return bool(((diff == 0) | allowed).all().item())
