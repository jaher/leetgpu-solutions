# Phase-2 spec: fp4-matmul (LeetGPU #89, hard).
# NVFP4 GEMM: y(fp16) = alpha * (dec(x_q)*xscale) @ (dec(w_q)*wscale)^T.
# FP4 E2M1 nibble table {0,.5,1,1.5,2,3,4,6}±; high nibble = even k,
# low nibble = odd k; per-16 blocks with E4M3 (fp8) scales passed as
# raw uint8 bit patterns (bias-7 exponent). fp64 reference (operands
# exact in double; only fp32 accumulation + fp16 rounding err), tol
# 0.1 + 5e-2 rel. Cases mirror the CUDA spec: statement example,
# zero-x, tiny 2-block, odd mn, neg alpha, 255x100, moderate,
# reduced perf.
import torch

FP4 = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.,
                    -0., -0.5, -1., -1.5, -2., -3., -4., -6.],
                   dtype=torch.float64, device="cuda")


def e4m3_decode(b):
    b = b.to(torch.int64) & 0xFF
    sign = torch.where((b >> 7) & 1 == 1, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    man = b & 7
    v = torch.where(exp == 0,
                    man.double() / 8.0 * 0.015625,
                    (1.0 + man.double() / 8.0) * 2.0 ** (exp.double() - 7.0))
    # NaN payload (exp==15 && man==7) never appears in the cases
    return sign * v


def _reference(xq, xs, wq, ws, alpha, M, N, K):
    # dequantize to fp64 (M, K) and (N, K), then GEMM
    xb = xq.to(torch.int64)
    wb = wq.to(torch.int64)
    hi_x = (xb >> 4) & 0xF
    lo_x = xb & 0xF
    hi_w = (wb >> 4) & 0xF
    lo_w = wb & 0xF
    # interleave: k even -> hi nibble, k odd -> lo nibble
    xd = torch.empty(M, K, dtype=torch.float64, device="cuda")
    xd[:, 0::2] = FP4[hi_x]
    xd[:, 1::2] = FP4[lo_x]
    wd = torch.empty(N, K, dtype=torch.float64, device="cuda")
    wd[:, 0::2] = FP4[hi_w]
    wd[:, 1::2] = FP4[lo_w]
    xsd = e4m3_decode(xs).double().view(M, K // 16)
    wsd = e4m3_decode(ws).double().view(N, K // 16)
    xsd = xsd.repeat_interleave(16, dim=1)
    wsd = wsd.repeat_interleave(16, dim=1)
    x = xd * xsd
    w = wd * wsd
    return alpha * (x @ w.t())


def _fill_fp4(shape, gen):
    return torch.randint(0, 256, shape, device="cuda", generator=g,
                         dtype=torch.uint8) if False else \
        torch.randint(0, 256, shape, device="cuda", generator=gen,
                      dtype=torch.uint8)


def _fill_scales(shape, gen):
    # scales in [0.5, 2.0] encoded per the CUDA fill_scales (bias-7)
    v = 0.5 + 1.5 * torch.rand(shape, device="cuda", generator=gen)
    e = torch.zeros(shape, dtype=torch.int64, device="cuda")
    t = v.clone()
    while True:
        m2 = t >= 2.0
        if not bool(m2.any()):
            break
        t = torch.where(m2, t * 0.5, t)
        e = torch.where(m2 & (e < 15), e + 1, e)
    while True:
        m1 = t < 1.0
        if not bool(m1.any()):
            break
        t = torch.where(m1, t * 2.0, t)
        e = torch.where(m1 & (e > -9), e - 1, e)
    man = ((t - 1.0) * 8.0 + 0.5).to(torch.int64).clamp(0, 7)
    man = torch.where(man > 7, torch.zeros_like(man), man)
    e2 = torch.where(man > 7, e + 1, e)
    field = e2 + 7
    return (field.to(torch.uint8) << 3) | man.to(torch.uint8)


def cases():
    cases = []
    # statement example
    xq = torch.tensor([[0x22] * 8, [0x11] * 8], dtype=torch.uint8,
                      device="cuda")
    wq = torch.tensor([[0x44] * 8, [0xAA] * 8], dtype=torch.uint8,
                      device="cuda")
    xs = torch.full((2, 1), 0x38, dtype=torch.uint8, device="cuda")
    ws = torch.full((2, 1), 0x38, dtype=torch.uint8, device="cuda")
    y = torch.full((2, 2), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 1.0, y, 2, 2, 16))
    g = torch.Generator(device="cuda").manual_seed(89)
    # zero-x
    M, N, K = 1, 2, 16
    xq = torch.zeros(M * K // 2, dtype=torch.uint8, device="cuda")
    wq = _fill_fp4((N * K // 2,), g)
    xs = torch.full((M, K // 16), 0x38, dtype=torch.uint8, device="cuda")
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq.view(M, -1), xs, wq.view(N, -1), ws, 1.0, y, M, N, K))
    # tiny 3x5 K=32 (two blocks)
    M, N, K = 3, 5, 32
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 1.0, y, M, N, K))
    # odd mn 30x50 K=64
    M, N, K = 30, 50, 64
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 0.125, y, M, N, K))
    # neg alpha 128x128 K=256
    M, N, K = 128, 128, 256
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, -2.0, y, M, N, K))
    # 255x100 K=128
    M, N, K = 255, 100, 128
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 0.125, y, M, N, K))
    # moderate 512x1024 K=1024
    M, N, K = 512, 1024, 1024
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 1.0 / 64.0, y, M, N, K))
    # perf shape (reduced to 1024x4096 K=1024)
    M, N, K = 1024, 4096, 1024
    xq = _fill_fp4((M, K // 2), g)
    wq = _fill_fp4((N, K // 2), g)
    xs = _fill_scales((M, K // 16), g)
    ws = _fill_scales((N, K // 16), g)
    y = torch.full((M, N), 777.0, dtype=torch.float16, device="cuda")
    cases.append((xq, xs, wq, ws, 1.0 / 64.0, y, M, N, K))
    return cases


def check(args):
    xq, xs, wq, ws, alpha, y, M, N, K = args
    ref = _reference(xq, xs, wq, ws, alpha, M, N, K)
    got = y.float()
    return torch.allclose(got, ref.float(), atol=0.1, rtol=5e-2)
