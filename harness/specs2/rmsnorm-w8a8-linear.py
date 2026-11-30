# Phase-2 spec: rmsnorm-w8a8-linear (LeetGPU #149, hard).
# Fused RMSNorm + dynamic per-token int8 quant + W8A8 GEMM:
#   y = x/sqrt(mean(x^2)+eps) * gamma
#   s_i = max_k |y_ik|/127 (s=0 -> q=0); q = clamp(round(y/s), -127, 127)
#   output[i,j] = s_i * w_scale_j * Σ_k q_ik W_jk   (exact int32 dot)
# round = round-half-to-even (torch.round). fp64 reference for the
# fp parts, EXACT int dot. tol 1e-2 (quantization-boundary wiggle
# allowed by the statement).
import torch


def _reference(x, gamma, W, w_scale, M, N, K):
    xd = x.double()
    gd = gamma.double()
    rms = torch.sqrt((xd * xd).mean(dim=1) + 1e-6)
    y = xd / rms[:, None] * gd[None, :]
    amax = y.abs().max(dim=1).values
    s = amax / 127.0
    q = torch.where((s > 0)[:, None],
                    torch.round(y / s[:, None].clamp(min=1e-30)),
                    torch.zeros_like(y)).clamp(-127, 127).to(torch.int32)
    # exact int dot
    Wd = W.to(torch.int64)
    out = torch.zeros(M, N, dtype=torch.float64, device=x.device)
    for j in range(N):
        dots = (q.to(torch.int64) * Wd[j][None, :]).sum(dim=1)
        out[:, j] = s.double() * w_scale.double()[j] * dots.double()
    return out


def _case(x, gamma, W, w_scale, out, M, N, K):
    return (x, gamma, W, w_scale, out, M, N, K)


def cases():
    cases = []
    # statement example
    x = torch.tensor([[3., -1., 0., 1.], [1., 1., 1., 1.]], device="cuda")
    gamma = torch.ones(4, device="cuda")
    W = torch.tensor([[1, 0, 0, 0], [0, 2, -2, 0], [10, 10, 10, 10]],
                     dtype=torch.int8, device="cuda")
    w_scale = torch.tensor([0.5, 0.25, 0.01], device="cuda")
    cases.append(_case(x, gamma, W, w_scale,
                       torch.full((2, 3), 777.0, device="cuda"), 2, 3, 4))
    g = torch.Generator(device="cuda").manual_seed(149)
    # all-zero row (s=0 -> q=0 -> output 0)
    x = torch.randn(4, 16, device="cuda", generator=g)
    x[2] = 0.0
    cases.append(_case(x, torch.rand(16, device="cuda", generator=g) + 0.5,
                       torch.randint(-127, 128, (8, 16), device="cuda",
                                     generator=g, dtype=torch.int8),
                       torch.rand(8, device="cuda", generator=g) * 0.01,
                       torch.full((4, 8), 777.0, device="cuda"), 4, 8, 16))
    # M=1
    M, N, K = 1, 8, 32
    cases.append(_case(torch.randn(M, K, device="cuda", generator=g),
                       torch.rand(K, device="cuda", generator=g) + 0.5,
                       torch.randint(-127, 128, (N, K), device="cuda",
                                     generator=g, dtype=torch.int8),
                       torch.rand(N, device="cuda", generator=g) * 0.01,
                       torch.full((M, N), 777.0, device="cuda"), M, N, K))
    # K=1
    M, N, K = 4, 8, 1
    cases.append(_case(torch.randn(M, K, device="cuda", generator=g),
                       torch.rand(K, device="cuda", generator=g) + 0.5,
                       torch.randint(-127, 128, (N, K), device="cuda",
                                     generator=g, dtype=torch.int8),
                       torch.rand(N, device="cuda", generator=g) * 0.01,
                       torch.full((M, N), 777.0, device="cuda"), M, N, K))
    # outlier token (60x)
    M, N, K = 4, 8, 32
    x = torch.randn(M, K, device="cuda", generator=g)
    x[1] *= 60.0
    cases.append(_case(x, torch.rand(K, device="cuda", generator=g) + 0.5,
                       torch.randint(-127, 128, (N, K), device="cuda",
                                     generator=g, dtype=torch.int8),
                       torch.rand(N, device="cuda", generator=g) * 0.01,
                       torch.full((M, N), 777.0, device="cuda"), M, N, K))
    # moderate perf-like
    M, N, K = 32, 64, 128
    cases.append(_case(torch.randn(M, K, device="cuda", generator=g),
                       torch.rand(K, device="cuda", generator=g) + 0.5,
                       torch.randint(-127, 128, (N, K), device="cuda",
                                     generator=g, dtype=torch.int8),
                       torch.rand(N, device="cuda", generator=g) * 0.01,
                       torch.full((M, N), 777.0, device="cuda"), M, N, K))
    return cases


def check(args):
    x, gamma, W, w_scale, out, M, N, K = args
    want = _reference(x, gamma, W, w_scale, M, N, K)
    got = out.double()
    ok = torch.allclose(got, want, atol=1e-2, rtol=1e-2) and \
        not torch.isnan(got).any() and not (got == 777.0).any()
    return bool(ok)
