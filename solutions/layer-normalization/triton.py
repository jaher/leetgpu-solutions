# Layer normalization (LeetGPU #113) — Triton on the GB10 (sm_121).
# One program per row: BLOCK >= C loads the row once, mean/var via
# tl.sum, normalize + affine, store. C is runtime (up to 512).
import torch
import triton
import triton.language as tl


@triton.jit
def _ln_kernel(x_ptr, w_ptr, b_ptr, o_ptr, C, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cc = tl.arange(0, BLOCK)
    cmask = cc < C
    x = tl.load(x_ptr + row * C + cc, mask=cmask, other=0.0)
    mean = tl.sum(x) / C
    diff = tl.where(cmask, x - mean, 0.0)
    var = tl.sum(diff * diff) / C
    inv = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cc, mask=cmask, other=0.0)
    b = tl.load(b_ptr + cc, mask=cmask, other=0.0)
    tl.store(o_ptr + row * C + cc, diff * inv * w + b, mask=cmask)


def solve(inp: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
          out: torch.Tensor, n: int, c: int, eps: float):
    BLOCK = 1024
    while BLOCK < c:
        BLOCK *= 2
    _ln_kernel[(n,)](inp, weight, bias, out, c, eps, BLOCK=BLOCK)
