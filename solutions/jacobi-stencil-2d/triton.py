# 2D Jacobi stencil (LeetGPU #69) — Triton on the GB10 (sm_121).
# One 5-point iteration: interior = 0.25*(N+S+W+E neighbors), boundary
# copied. One program per (BLOCK_R, BLOCK_C) tile; interior elements
# load the four neighbors with shifted views (halo handled by the mask
# + other), boundary programs copy through the same kernel via the
# where on the border predicate.
import torch
import triton
import triton.language as tl


@triton.jit
def _jacobi_kernel(x_ptr, o_ptr, rows, cols,
                   BR: tl.constexpr, BC: tl.constexpr):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    r = pr * BR + tl.arange(0, BR)
    c = pc * BC + tl.arange(0, BC)
    rmask = r < rows
    cmask = c < cols
    m = rmask[:, None] & cmask[None, :]
    x = tl.load(x_ptr + r[:, None] * cols + c[None, :], mask=m, other=0.0)
    is_border = (r[:, None] == 0) | (r[:, None] == rows - 1) \
        | (c[None, :] == 0) | (c[None, :] == cols - 1)
    n = tl.load(x_ptr + (r - 1)[:, None] * cols + c[None, :],
                mask=m & (r > 0)[:, None], other=0.0)
    s = tl.load(x_ptr + (r + 1)[:, None] * cols + c[None, :],
                mask=m & (r < rows - 1)[:, None], other=0.0)
    wv = tl.load(x_ptr + r[:, None] * cols + (c - 1)[None, :],
                 mask=m & (c > 0)[None, :], other=0.0)
    e = tl.load(x_ptr + r[:, None] * cols + (c + 1)[None, :],
                mask=m & (c < cols - 1)[None, :], other=0.0)
    avg = 0.25 * (n + s + wv + e)
    out = tl.where(is_border, x, avg)
    tl.store(o_ptr + r[:, None] * cols + c[None, :], out, mask=m)


def solve(inp: torch.Tensor, out: torch.Tensor, rows: int, cols: int):
    BR, BC = 32, 32
    grid = ((rows + BR - 1) // BR, (cols + BC - 1) // BC)
    _jacobi_kernel[grid](inp, out, rows, cols, BR=BR, BC=BC, num_warps=4)
