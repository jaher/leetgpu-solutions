# NVFP4 matmul (LeetGPU #89, hard) — PyTorch on the GB10.
# Dequantize both operands to fp64 (FP4 E2M1 and E4M3 values are
# exact in double), then one fp64 GEMM; alpha applied after, downcast
# to fp16 at the end. Nibble unpack: high nibble = even k, low =
# odd k; per-16 block scales expanded with repeat_interleave.
# O(M*N*K) fp64 GEMM — reduced shapes are seconds-scale; the
# tolerance (0.1 + 5e-2 rel) absorbs any accumulation order.
import torch

FP4 = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.,
                    -0., -0.5, -1., -1.5, -2., -3., -4., -6.],
                   dtype=torch.float64, device="cuda")


def _e4m3(b):
    b = b.to(torch.int64) & 0xFF
    sign = torch.where((b >> 7) & 1 == 1, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    man = b & 7
    v = torch.where(exp == 0,
                    man.double() / 8.0 * 0.015625,
                    (1.0 + man.double() / 8.0) * 2.0 ** (exp.double() - 7.0))
    return sign * v


def solve(x_q: torch.Tensor, x_scales: torch.Tensor, w_q: torch.Tensor,
          w_scales: torch.Tensor, alpha: float, y: torch.Tensor,
          M: int, N: int, K: int):
    xb = x_q.view(M, K // 2).to(torch.int64)
    wb = w_q.view(N, K // 2).to(torch.int64)
    xd = torch.empty(M, K, dtype=torch.float64, device="cuda")
    xd[:, 0::2] = FP4[(xb >> 4) & 0xF]
    xd[:, 1::2] = FP4[xb & 0xF]
    wd = torch.empty(N, K, dtype=torch.float64, device="cuda")
    wd[:, 0::2] = FP4[(wb >> 4) & 0xF]
    wd[:, 1::2] = FP4[wb & 0xF]
    xs = _e4m3(x_scales.view(M, K // 16)).double().repeat_interleave(16,
                                                                     dim=1)
    ws = _e4m3(w_scales.view(N, K // 16)).double().repeat_interleave(16,
                                                                     dim=1)
    x = xd * xs
    w = wd * ws
    y.copy_((alpha * (x @ w.t())).to(torch.float16))
