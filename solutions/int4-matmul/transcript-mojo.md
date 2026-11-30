# Mojo Transcript — INT4 Weight-Only Quantized MatMul (LeetGPU #81, medium)

## Goal

Phase-2 Mojo port of W4A16 GEMM on the GB10 (Mojo 1.2.0, max.gpu
driver path). Same semantics: HIGH nibble = even k, LOW = odd k,
value = nibble−8, group scale per k//G, fp16 in / fp64 accumulate.

## Design

One thread per (row m, n-block of 8): each thread sweeps k once per n,
unpacks the nibble from `wq[n * (K/2) + k//2]` with a branch on k%2
(high nibble for even k), multiplies by `sc[n * (K//G) + k//G]`, and
accumulates in fp64 against x widened to fp32. Output fp32 (widened
host buffer) compared against an fp64 host reference with the CUDA
harness's atol=0.05 + rtol=0.01·|want| tolerance. No atomics needed —
every output element has exactly one owner thread (this driver path
has no atomics anyway).

## Development

### Attempt 1: 1-D grid, n-block axis never launched — integral-image bug #2

First draft computed `grid_dim=M * ntb` (flat) but read the n-block
from `block_idx.y` in the kernel — Y is 1 in a 1-D launch, so every
block ran n-block 0: case 3 (16×16×32) had rows n ≥ 8 all 0.0 while
rows 0–7 were correct (flat index 8 = first unwritten slot). This is
the same grid-axis discipline failure as integral-image #77 (kernel
read block_idx.x for rows but the grid put rows on Y) — the lesson is
now "the kernel's block_idx.{x,y,z} MUST match the launch grid tuple's
axis assignment, and a FLAT grid means y == z == 1". Fixed with an
explicit 2-D launch `grid_dim=(M, ntb)`.

### Lesson

The memory rule says grid-axis discipline; this adds the corollary:
when you flatten a 2-D grid into one axis yourself, you ALSO have to
flatten the decode in the kernel (nb = pid / ntb or pid % M). Don't
mix a flat launch with a 2-D decode.

## Result

PASS all 5 self-check shapes. Files:
solutions/int4-matmul/int4_matmul.mojo, mojo.py. Verified with
harness/test_phase2.py mojo int4-matmul and
tests/run_exercise.sh int4-matmul.
