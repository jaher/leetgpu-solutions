# INT8 quantized matmul (LeetGPU #32) — pure PyTorch (no custom CUDA) on
# the GB10. C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC, -128, 127) with the
# product sum accumulated exactly: torch has no int mm on cuda (Int/Short
# both unimplemented), so the shifted operands (int16 range [-255,255],
# product sums |.| <= 255*255*K = 1.3e8 < 2^24 fp32-exact... actually 2^24
# is 1.7e7 < 1.3e8 — fp32 NOT exact for the largest sums) go through
# float64: exact for all int32-valued sums (<< 2^53). rint = round-half-
# to-even = torch.round. Output written via copy_.
import torch


def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
          scale_a: float, scale_b: float, scale_c: float,
          za: int, zb: int, zc: int, m: int, n: int, k: int):
    a_shift = a.double() - za
    b_shift = b.double() - zb
    corr = a_shift @ b_shift                 # fp64 exact for int32 sums
    scaled = corr.float() * (scale_a * scale_b / scale_c)
    res = (torch.round(scaled) + zc).clamp_(-128, 127)
    c.copy_(res.to(torch.int8))
