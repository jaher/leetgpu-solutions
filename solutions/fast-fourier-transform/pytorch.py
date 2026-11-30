# Fast Fourier Transform (LeetGPU #39, hard) — PyTorch on the GB10.
# 1-D complex FFT, interleaved re/im fp32, N a power of two, no
# cuFFT — implement the Cooley-Tukey butterflies directly on tensors
# (torch.fft would be "an external FFT", and the statement wants the
# algorithm). Iterative radix-2 DIT: bit-reversal gather, then
# log2(N) stages; each stage is a batched complex butterfly over
# (N/2span, span) views with twiddles exp(-j*pi*m/span) computed
# once per stage. fp64 internals (1e-3 tolerance is generous),
# downcast once at the end.
import torch


def solve(signal: torch.Tensor, spectrum: torch.Tensor, n: int):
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
        a = torch.cat([u + t, u - t], dim=1).reshape(-1)
        span <<= 1
    spectrum[0::2] = a.real.float()
    spectrum[1::2] = a.imag.float()
