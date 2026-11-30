# Phase-2 spec: fast-fourier-transform (LeetGPU #39, hard).
# 1-D complex FFT, interleaved re/im fp32, N up to 262144 (power of
# two), no cuFFT. X_k = sum_n x_n exp(-j*2*pi*k*n/N). fp64 iterative
# radix-2 reference (agrees with the true DFT to ~1e-12; kernel at
# 1e-3 tolerance is safe). Cases mirror the CUDA spec: statement
# examples (impulse, all-ones), N=1 identity, DC signal, pure cosine
# (spikes at k and N-k), random 1024/4096/16384, perf 262144
# (reduced here — the fp64 reference FFT is O(N log N) host-side).
import torch


def _reference(signal, n):
    # double iterative radix-2 FFT (same as the CUDA spec's cpu_fft)
    a = torch.complex(signal[0::2].double(), signal[1::2].double())
    bits = 0
    while (1 << bits) < n:
        bits += 1
    idx = torch.arange(n, device="cuda")
    rev = torch.zeros(n, dtype=torch.int64, device="cuda")
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    a = a[rev]
    span = 1
    while span < n:
        m = torch.arange(span, device="cuda", dtype=torch.float64)
        w = torch.exp(-1j * torch.pi * m / span)
        aw = a.view(-1, 2 * span)
        u = aw[:, :span]
        t = aw[:, span:] * w[None, :]
        aw = torch.cat([u + t, u - t], dim=1)
        a = aw.reshape(-1)
        span <<= 1
    return a


def cases():
    cases = []
    # statement example 1: impulse
    s = torch.tensor([1., 0., 0., 0., 0., 0., 0., 0.], device="cuda")
    out = torch.full((8,), 777.0, device="cuda")
    cases.append((s, out, 4))
    # statement example 2
    s = torch.tensor([1., 0., 1., 0.], device="cuda")
    out = torch.full((4,), 777.0, device="cuda")
    cases.append((s, out, 2))
    # N=1 identity
    s = torch.tensor([3.5, -2.0], device="cuda")
    out = torch.full((2,), 777.0, device="cuda")
    cases.append((s, out, 1))
    # DC: all ones -> single spike at k=0
    s = torch.zeros(16, device="cuda")
    s[0::2] = 1.0
    out = torch.full((16,), 777.0, device="cuda")
    cases.append((s, out, 8))
    # pure cosine: cos(2*pi*3*n/16) -> spikes at k=3 and k=13
    n = 16
    nn = torch.arange(n, device="cuda", dtype=torch.float32)
    s = torch.zeros(2 * n, device="cuda")
    s[0::2] = torch.cos(2 * torch.pi * 3 * nn / n)
    out = torch.full((2 * n,), 777.0, device="cuda")
    cases.append((s, out, n))
    g = torch.Generator(device="cuda").manual_seed(39)
    for n in (1024, 4096, 16384):
        s = torch.randn(2 * n, device="cuda", generator=g)
        out = torch.full((2 * n,), 777.0, device="cuda")
        cases.append((s, out, n))
    # perf shape (reduced: 65536 keeps the fp64 ref fast)
    n = 65536
    s = torch.randn(2 * n, device="cuda", generator=g)
    out = torch.full((2 * n,), 777.0, device="cuda")
    cases.append((s, out, n))
    return cases


def check(args):
    signal, out, n = args
    ref = _reference(signal, n)
    got = torch.complex(out[0::2].double(), out[1::2].double())
    mag = ref.abs()
    tol = 1e-3 + 1e-3 * mag
    err = (got.real - ref.real).abs()
    err2 = (got.imag - ref.imag).abs()
    return bool((torch.maximum(err, err2) <= tol).all())
