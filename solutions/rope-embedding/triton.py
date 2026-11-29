# Rotary positional embedding (LeetGPU #61) — Triton on the GB10 (sm_121).
# rotate-half RoPE split into two half-kernels' worth of work in one
# program: each program handles a (BLOCK_M, H) tile of the FIRST half and
# derives the second half's outputs from the same loads (x1/x2 pairs live
# H columns apart — one load each, two stores).
import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(q_ptr, cos_ptr, sin_ptr, o_ptr, M, H, D,
                 BM: tl.constexpr, BH: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rh = pid_h * BH + tl.arange(0, BH)
    mmask = rm < M
    hmask = rh < H
    mask = mmask[:, None] & hmask[None, :]
    base = rm[:, None] * D
    x1 = tl.load(q_ptr + base + rh[None, :], mask=mask, other=0.0)
    x2 = tl.load(q_ptr + base + H + rh[None, :], mask=mask, other=0.0)
    c1 = tl.load(cos_ptr + base + rh[None, :], mask=mask, other=0.0)
    c2 = tl.load(cos_ptr + base + H + rh[None, :], mask=mask, other=0.0)
    s1 = tl.load(sin_ptr + base + rh[None, :], mask=mask, other=0.0)
    s2 = tl.load(sin_ptr + base + H + rh[None, :], mask=mask, other=0.0)
    # out[:, :H] = x1*c1 - x2*s1 ; out[:, H:] = x2*c2 + x1*s2
    tl.store(o_ptr + base + rh[None, :], x1 * c1 - x2 * s1, mask=mask)
    tl.store(o_ptr + base + H + rh[None, :], x2 * c2 + x1 * s2, mask=mask)


def solve(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
          out: torch.Tensor, m: int, d: int):
    h = d // 2
    BM, BH = 32, 64
    grid = ((m + BM - 1) // BM, (h + BH - 1) // BH)
    _rope_kernel[grid](q, cos, sin, out, m, h, d, BM=BM, BH=BH)
