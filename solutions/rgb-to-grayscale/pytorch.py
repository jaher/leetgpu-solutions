# RGB to grayscale (LeetGPU #66) — pure PyTorch (no custom CUDA) on the GB10.
# gray = 0.299*R + 0.587*G + 0.114*B via the strided view; torch.sum of a
# weighted stack would allocate — the explicit mad chain fills out directly.
import torch


def solve(inp: torch.Tensor, out: torch.Tensor, width: int, height: int):
    n = width * height
    # flat arithmetic on the strided channel views (keeps out 1-D, no resize)
    r = inp[0::3]
    g = inp[1::3]
    b = inp[2::3]
    torch.mul(r, 0.299, out=out)
    out.add_(g * 0.587)
    out.add_(b * 0.114)
