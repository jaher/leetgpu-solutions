# Matrix transpose (LeetGPU #3) — Triton on the GB10 (sm_121).
# output(cols, rows) = transpose(input(rows, cols)).
# Tiled with BLOCKxBLOCK programs: coalesced 2D load into registers, then a
# transposed store; the L2 absorbs the strided side (same structure as the
# phase-1 padded-smem kernel, with Triton's tile abstraction doing the work).
import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(a_ptr, o_ptr, rows, cols, BLOCK: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK + tl.arange(0, BLOCK)
    c = pid_c * BLOCK + tl.arange(0, BLOCK)
    a_ptrs = a_ptr + r[:, None] * cols + c[None, :]
    a = tl.load(a_ptrs, mask=(r[:, None] < rows) & (c[None, :] < cols), other=0.0)
    o_ptrs = o_ptr + c[:, None] * rows + r[None, :]
    tl.store(o_ptrs, tl.trans(a), mask=(c[:, None] < cols) & (r[None, :] < rows))


def solve(inp: torch.Tensor, out: torch.Tensor, rows: int, cols: int):
    BLOCK = 64
    grid = ((rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK)
    _transpose_kernel[grid](inp, out, rows, cols, BLOCK=BLOCK)
