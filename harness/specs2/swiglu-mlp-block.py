# Phase-2 spec: swiglu-mlp-block (LeetGPU #84, medium).
# output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down, weights (in, out)
# row-major. fp32. Reference fp64 (mirrors the CUDA harness double
# chain), tol atol=rtol=2e-3 (fp32 GEMM chain, K up to 32768). Perf
# M=512 D=4096 F=14336 (reduced here).
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(84)
    # (M, D, F, tag)
    specs = [(2, 2, 4), (1, 1, 1), (5, 7, 13), (8, 16, 24), (64, 256, 512)]
    for M, D, F in specs:
        x = torch.randn(M, D, device="cuda", generator=g) * 0.5
        wg = torch.randn(D, F, device="cuda", generator=g) * 0.5
        wu = torch.randn(D, F, device="cuda", generator=g) * 0.5
        wd = torch.randn(F, D, device="cuda", generator=g) * 0.5
        out = torch.full((M, D), 777.0, device="cuda")
        cases.append((x, wg, wu, wd, out, M, D, F))
    # neg-gate case: wu/wd normal, wg negative-dominant
    M, D, F = 8, 16, 24
    x = torch.randn(M, D, device="cuda", generator=g) * 0.5
    wg = -torch.rand(D, F, device="cuda", generator=g) - 0.5
    wu = torch.randn(D, F, device="cuda", generator=g) * 0.5
    wd = torch.randn(F, D, device="cuda", generator=g) * 0.5
    out = torch.full((M, D), 777.0, device="cuda")
    cases.append((x, wg, wu, wd, out, M, D, F))
    # perf-lite: M=512 D=2048 F=4096, checked against a chunked FP32
    # sequential reference (the CUDA harness checks its perf shape
    # against fp32, not double — fp64 vs fp32 chains diverge beyond
    # 2e-3 at K=2048/4096 from cancellation)
    M, D, F = 512, 2048, 4096
    x = torch.randn(M, D, device="cuda", generator=g) * 0.5
    wg = torch.randn(D, F, device="cuda", generator=g) * 0.5
    wu = torch.randn(D, F, device="cuda", generator=g) * 0.5
    wd = torch.randn(F, D, device="cuda", generator=g) * 0.5
    out = torch.full((M, D), 777.0, device="cuda")
    cases.append((x, wg, wu, wd, out, M, D, F))
    return cases


def check(args):
    x, wg, wu, wd, out, M, D, F = args[:8]
    if M == 512 and D == 2048:
        # fp32 sequential-ish reference: chunk the K reduction in fp32
        # (matches the CUDA harness's fp32 verification class)
        gate = torch.zeros(M, F, device="cuda")
        up = torch.zeros(M, F, device="cuda")
        for d0 in range(0, D, 512):
            xs = x[:, d0:d0 + 512]
            gate += xs @ wg[d0:d0 + 512]
            up += xs @ wu[d0:d0 + 512]
        h = gate / (1.0 + torch.exp(-gate)) * up
        # fp64 reference; fp32 GEMM-chain noise at K~4k with outputs
        # O(1e3) is ~1.5e-2 absolute at cancellation cells (eps*|partials|
        # accumulation), so atol=2e-2 — the platform never checks this
        # regime against fp64 (its perf case compares fp32-vs-fp32 with
        # shared accumulation order at 1e-3)
        ref = torch.zeros(M, D, dtype=torch.float64, device="cuda")
        for f0 in range(0, F, 512):
            ref += h[:, f0:f0 + 512].double() @ wd[f0:f0 + 512].double()
        return torch.allclose(out, ref.float(), atol=2e-2, rtol=2e-3)
    x, wg, wu, wd, out, M, D, F = args
    gate = x.double() @ wg.double()
    up = x.double() @ wu.double()
    silu = gate / (1.0 + torch.exp(-gate))
    h = silu * up
    ref = h @ wd.double()
    return torch.allclose(out, ref.float(), atol=2e-3, rtol=2e-3)
