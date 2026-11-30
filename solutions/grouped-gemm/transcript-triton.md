# Triton Transcript — Grouped GEMM (LeetGPU #99, medium)

## Goal

Phase-2 Triton port of MoE-style grouped GEMM: A (M_total, K) split
into G contiguous row groups by group_offsets; C[s:e] = A[s:e] @ B[g]
with B (G, K, N) stacked per-group weights (NOT transposed). Empty
groups write nothing. fp32, tol atol=rtol=1e-4 (fp64 reference).
Perf G=8, M=8192, K=1024, N=2048.

## Design

One kernel launch per non-empty group (host reads group_offsets via
.tolist() — G ≤ 64 launches): grid (N-tiles, row-tiles within the
group); the kernel receives (s, e, g) as scalar arguments, so the
body is a plain GEMM tile: A rows [s, e), B[g] as (K, N), ieee dot.
Row masks (rm < e) handle ragged row tiles; empty groups are skipped
by the host loop. The alternative — deriving the group in-kernel via
binary search per tile — adds per-tile work for zero launch savings
at G ≤ 64.

## Development

### Attempt 1: passed first try

All 10 spec cases pass: single-row group, empty groups at boundaries
([0, 4, 0, 2, 0]), 8 uneven groups, non-pow2 dims (33×27), zero-A,
all-negative, MoE-style 8×1900×128×512, mixed empties ([1, 0, 3, 0,
2, 5]).

## Result

PASS all 10 shapes. Files: solutions/grouped-gemm/triton.py. Verified
with harness/test_phase2.py triton grouped-gemm and
tests/run_exercise.sh grouped-gemm.
