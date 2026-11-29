# Sparse matrix-vector multiplication (LeetGPU #18) — Triton on the GB10.
# A arrives as a DENSE M*N row-major buffer (nnz informational); the
# reference does a dense matvec. One program per row (plus strided
# programs for wide rows): a warp-shaped (32,) block strides the row's
# N elements coalesced and tl.sum reduces — the Triton analogue of the
# phase-1 warp-shuffle kernel. tl.dot is not usable (N-dim vector, no
# second matrix axis).
import torch
import triton
import triton.language as tl


@triton.jit
def _spmv_kernel(a_ptr, x_ptr, y_ptr, n, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row * N
    lanes = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, N, BLOCK):
        m = (i + lanes) < n
        acc += tl.load(a_ptr + base + i + lanes, mask=m, other=0.0) * \
            tl.load(x_ptr + i + lanes, mask=m, other=0.0)
    tl.store(y_ptr + row, tl.sum(acc))


def solve(a: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
          m: int, n: int, nnz: int):
    _spmv_kernel[(m,)](a, x, y, n, n, BLOCK=1024, num_warps=8)
