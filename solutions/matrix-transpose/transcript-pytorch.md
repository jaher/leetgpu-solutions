# matrix-transpose — PyTorch transcript

## Goal

LeetGPU #3 (easy), phase 2, pure-torch path: `output(cols, rows) =
input.T` on the GB10; `solve(inp, out, rows, cols)` fills the
pre-allocated `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

One line: `out.copy_(inp.transpose(0, 1))` — the view is free; `copy_`
launches torch's transpose-copy kernel that writes the destination
contiguously.

## Development

Single pass. The alternative `out = inp.t().contiguous()` allocates a
fresh tensor (breaks the fill-in-place contract); `out.t().copy_(inp)`
would write strided — copy_ into the row-major `out` directly is correct.

## Verification

`python3 harness/test_phase2.py pytorch matrix-transpose` → PASS (13
cases, exact equality).

## Benchmarks (GB10, sm_121; 7000×6000 fp32, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=64 | 1.553 ms | 216 GB/s |
| mojo 16×16 | 1.612 ms | 208 GB/s |
| pytorch copy_ | 2.630 ms | 128 GB/s |
| torch .t().contiguous() | 2.588 ms | 130 GB/s |

## Teaching pass

- `dst.copy_(src_view)` is the in-place transpose idiom: `src.transpose`
  is a view (zero cost) and `copy_` materializes it into the
  caller-provided buffer.
- The library transpose-copy is the slowest of the three phase-2 paths on
  this shape — a reminder that torch's eager elementwise/copy kernels are
  tuned for generality, not peak streaming on unusual access patterns.
