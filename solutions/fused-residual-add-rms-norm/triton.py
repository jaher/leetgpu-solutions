# Fused Residual Add + RMS Norm (LeetGPU #83) — Triton on the GB10
# (sm_121). One program per row: load the row in C-chunks, accumulate
# the sum of squares in fp32, then a second pass re-adds and scales by
# 1/rms * weight (z is never materialized in global memory). fp32 math.
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_kernel(x_ptr, r_ptr, w_ptr, o_ptr, N, C, eps,
                BC: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * C
    s2 = 0.0
    for c0 in range(0, C, BC):
        rc = c0 + tl.arange(0, BC)
        m = rc < C
        z = tl.load(x_ptr + base + rc, mask=m, other=0.0) + \
            tl.load(r_ptr + base + rc, mask=m, other=0.0)
        s2 += tl.sum(z * z, axis=0)
    inv = 1.0 / tl.sqrt(s2 / C + eps)
    for c0 in range(0, C, BC):
        rc = c0 + tl.arange(0, BC)
        m = rc < C
        z = tl.load(x_ptr + base + rc, mask=m, other=0.0) + \
            tl.load(r_ptr + base + rc, mask=m, other=0.0)
        w = tl.load(w_ptr + rc, mask=m, other=0.0)
        tl.store(o_ptr + base + rc, z * inv * w, mask=m)


def solve(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
          out: torch.Tensor, N: int, C: int, eps: float):
    BC = 1024
    _rms_kernel[(N,)](x, residual, weight, out, N, C, eps, BC=BC,
                      num_warps=8)
