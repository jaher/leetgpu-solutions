# Phase-2 spec: lora-linear (LeetGPU #85, medium).
# out = x @ W.T + lora_scale * (x @ A.T) @ B.T. W (d_out, d_in),
# A (rank, d_in), B (d_out, rank). fp32. Reference fp64 (mirrors the
# CUDA harness double chain), tol atol=rtol=1e-3 (compare_f 1e-3/1e-3).
# Cases: tiny rank=1, small, moderate, perf-lite 256x1024x1024 r=64
# (perf shape 4096^2 checked at the fp32 noise floor, see swiglu #84).
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(85)
    specs = [(1, 4, 4, 1, 0.5), (2, 8, 8, 2, 0.5), (4, 16, 16, 1, 0.5),
             (16, 64, 64, 8, 0.5), (32, 128, 64, 16, 0.5)]
    for batch, din, dout, rank, scale in specs:
        x = torch.empty(batch, din, device="cuda").uniform_(-1, 1, generator=g)
        w = torch.empty(dout, din, device="cuda").uniform_(-0.1, 0.1, generator=g)
        a = torch.empty(rank, din, device="cuda").uniform_(-0.1, 0.1, generator=g)
        b = torch.empty(dout, rank, device="cuda").uniform_(-0.1, 0.1, generator=g)
        out = torch.full((batch, dout), 777.0, device="cuda")
        cases.append((x, w, a, b, out, batch, din, dout, rank, scale))
    # perf-lite: 256x1024x1024 r=64 (K*dout ~ 1e6 per row, fp64 ref ok)
    batch, din, dout, rank, scale = 256, 1024, 1024, 64, 0.015625
    x = torch.empty(batch, din, device="cuda").uniform_(-1, 1, generator=g)
    w = torch.empty(dout, din, device="cuda").uniform_(-0.1, 0.1, generator=g)
    a = torch.empty(rank, din, device="cuda").uniform_(-0.1, 0.1, generator=g)
    b = torch.empty(dout, rank, device="cuda").uniform_(-0.1, 0.1, generator=g)
    out = torch.full((batch, dout), 777.0, device="cuda")
    cases.append((x, w, a, b, out, batch, din, dout, rank, scale))
    return cases


def check(args):
    x, w, a, b, out, batch, din, dout, rank, scale = args
    base = x.double() @ w.double().t()
    lora = (x.double() @ a.double().t()) @ b.double().t()
    ref = base + scale * lora
    return torch.allclose(out, ref.float(), atol=1e-3, rtol=1e-3)
