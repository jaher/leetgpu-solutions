# Phase-2 spec: 2d-fft (LeetGPU #78).
# 2D DFT via row-column decomposition; interleaved re/im, row-major.
# Reference: fp64 row FFT then column FFT (mirrors fft2d_ref).
# tol = 5e-3 * (1 + max(M,N)/256) * (1 + 0.05*|ref|). Perf M=N=2048.
import torch


def cases():
    cases = []
    g = torch.Generator(device="cuda").manual_seed(5)
    # statement example: 2x2 impulse
    x0 = torch.zeros(2, 2, 2, device="cuda")
    x0[0, 0, 0] = 1.0
    cases.append((x0.view(2, 2, 2), torch.full((2, 2, 2), 777.0,
                 device="cuda"), 2, 2))
    for m, n in [(4, 4), (8, 16), (64, 32), (256, 256)]:
        x = torch.empty(m, n, 2, device="cuda").uniform_(-1, 1, generator=g)
        o = torch.full((m, n, 2), 777.0, device="cuda")
        cases.append((x, o, m, n))
    return cases


def check(args):
    x, o, m, n = args
    # fp64 row-then-column FFT (mirrors fft2d_ref)
    xd = x.double()
    rows = torch.fft.fft(xd, dim=1)     # over N (last dim holds re/im pairs)
    # torch.fft on the last dim treats it as complex when shape (..., 2)?
    # No — use complex views: build complex tensors explicitly.
    xc = torch.view_as_complex(xd.contiguous())         # (M, N)
    fc = torch.fft.fft(xc, dim=1)                        # rows
    fc = torch.fft.fft(fc, dim=0)                        # columns
    ref = torch.view_as_real(fc.contiguous())            # (M, N, 2)
    tol = 5e-3 * (1.0 + max(m, n) / 256.0) * (1.0 + 0.05 * ref.abs())
    return bool(((o - ref).abs() <= tol).all().item())
