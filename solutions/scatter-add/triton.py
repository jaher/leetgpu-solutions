# Scatter add (LeetGPU #125) — Triton on the GB10 (sm_121).
# One program per source row: atomically adds the D-vector into
# output[index]. D is runtime (up to 128); the atomic_add mask covers
# the D tail. Row-granularity atomics (one row's D floats) keep
# conflicts bounded by duplicate indices.
import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_kernel(src_ptr, ix_ptr, out_ptr, D, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.load(ix_ptr + row)
    cc = tl.arange(0, BLOCK_D)
    dmask = cc < D
    v = tl.load(src_ptr + row * D + cc, mask=dmask, other=0.0)
    tl.atomic_add(out_ptr + ix * D + cc, v, mask=dmask)


def solve(src: torch.Tensor, index: torch.Tensor, output: torch.Tensor,
          n: int, d: int, m: int):
    output.zero_()
    BD = 128
    while BD < d:
        BD *= 2
    _scatter_kernel[(n,)](src, index, output, d, BLOCK_D=BD)
