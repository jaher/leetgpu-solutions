# 2D FFT (LeetGPU #78) — pure PyTorch (no custom CUDA) on the GB10.
# Row-then-column DFT via torch.fft.fft on the complex view (fp32 in,
# fp32 out — matches the tolerance class); output via copy_ of the
# interleaved re/im view.
import torch


def solve(signal: torch.Tensor, spectrum: torch.Tensor, m: int, n: int):
    xc = torch.view_as_complex(signal.contiguous().view(m, n, 2))
    fc = torch.fft.fft(xc, dim=1)
    fc = torch.fft.fft(fc, dim=0)
    spectrum.copy_(torch.view_as_real(fc.contiguous()).view(m, n, 2))
