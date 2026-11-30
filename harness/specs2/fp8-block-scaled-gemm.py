# Phase-2 spec: fp8-block-scaled-gemm (LeetGPU #140, hard).
# FP8 E4M3 block-scaled GEMM: x[m,k] = e4m3(x_q)*x_scales[m, k//128];
# w[n,k] = e4m3(w_q)*w_scales[n, k//128]; y[m,n] = Σ_k x·w (fp16 out).
# E4M3 decode via torch float8_e4m3fn view. fp64 reference, tol 1e-2
# (fp16 output + fp8 inputs; the CUDA harness compares fp16 with a
# loose tolerance). Cases: the statement example (hand-checked),
# M=N=1, K=128 min, negative scales-free (scales positive), moderate
# perf-like shape.
import torch


def _e4m3_decode(q):
    return q.view(torch.uint8).to(torch.int16).view(torch.float8_e4m3fn) \
        if False else q.float()  # q arrives as float8 tensor; decode below


def _reference(x_q, w_q, xs, ws, M, N, K):
    xd = x_q.float()                      # float8 -> fp32 decode
    wd = w_q.float()
    # block-scale broadcast: scales (M, K//128) -> per-k
    kb = K // 128
    xs_full = xs.double().repeat_interleave(128, dim=1)     # (M, K)
    ws_full = ws.double().repeat_interleave(128, dim=1)     # (N, K)
    x = xd.double() * xs_full
    w = wd.double() * ws_full
    return (x @ w.t()).half()


def _case(x_q, w_q, xs, ws, y, M, N, K):
    return (x_q, w_q, xs, ws, y, M, N, K)


def cases():
    cases = []
    # statement example: M=N=2, K=128, scales 1
    xq = torch.tensor([[0x38] * 128, [0x30] * 128], dtype=torch.uint8,
                      device="cuda").view(torch.float8_e4m3fn)
    wq = torch.tensor([[0x40] * 128, [0xB8] * 128], dtype=torch.uint8,
                      device="cuda").view(torch.float8_e4m3fn)
    xs = torch.ones(2, 1, device="cuda")
    ws = torch.ones(2, 1, device="cuda")
    cases.append(_case(xq, wq, xs, ws,
                       torch.full((2, 2), 777.0, dtype=torch.float16,
                                  device="cuda"), 2, 2, 128))
    g = torch.Generator(device="cpu").manual_seed(140)
    # M=N=1, K=128
    M, N, K = 1, 1, 128
    xq = torch.randn(M, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    wq = torch.randn(N, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    xs = torch.rand(M, K // 128, generator=g).to("cuda") * 3 + 0.1
    ws = torch.rand(N, K // 128, generator=g).to("cuda") * 3 + 0.1
    cases.append(_case(xq, wq, xs, ws,
                       torch.full((M, N), 777.0, dtype=torch.float16,
                                  device="cuda"), M, N, K))
    # K=128 min with varied scales
    M, N, K = 4, 8, 128
    xq = torch.randn(M, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    wq = torch.randn(N, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    xs = torch.rand(M, K // 128, generator=g).to("cuda") * 3 + 0.1
    ws = torch.rand(N, K // 128, generator=g).to("cuda") * 3 + 0.1
    cases.append(_case(xq, wq, xs, ws,
                       torch.full((M, N), 777.0, dtype=torch.float16,
                                  device="cuda"), M, N, K))
    # K=512 (4 blocks), moderate
    M, N, K = 16, 16, 512
    xq = torch.randn(M, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    wq = torch.randn(N, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    xs = torch.rand(M, K // 128, generator=g).to("cuda") * 3 + 0.1
    ws = torch.rand(N, K // 128, generator=g).to("cuda") * 3 + 0.1
    cases.append(_case(xq, wq, xs, ws,
                       torch.full((M, N), 777.0, dtype=torch.float16,
                                  device="cuda"), M, N, K))
    # larger: M=32, N=64, K=1024
    M, N, K = 32, 64, 1024
    xq = torch.randn(M, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    wq = torch.randn(N, K, generator=g).clamp(-3, 3).to(
        torch.float8_e4m3fn).to("cuda")
    xs = torch.rand(M, K // 128, generator=g).to("cuda") * 3 + 0.1
    ws = torch.rand(N, K // 128, generator=g).to("cuda") * 3 + 0.1
    cases.append(_case(xq, wq, xs, ws,
                       torch.full((M, N), 777.0, dtype=torch.float16,
                                  device="cuda"), M, N, K))
    return cases


def check(args):
    x_q, w_q, xs, ws, y, M, N, K = args
    want = _reference(x_q, w_q, xs, ws, M, N, K)
    got = y.float()
    ok = torch.allclose(got, want.float(), atol=1e-1, rtol=1e-2) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
