# Transcript — 3D Subarray Sum (LeetGPU #49, medium)

Family solution — the kernel and design discussion are shared with
solutions/subarray-sum/transcript.md. This problem's shape: N×M×K
(depth-major), warp-per-(depth,row) pair with grid-stride over the pair
space, column walk [S_COL..E_COL].

```
$ ./harness/test.sh 3d-subarray-sum
== 3d-subarray-sum
PASS
```

Cases: full 2×2×2, single-depth slice, mixed slice, and the 500³ perf shape
(depths 11..498). Verified on GB10 (sm_121), nvcc 13.0; sm_90 and sm_100
compile-verified.

## Vectorization round (audit 2026-11-29)

- **Before**: warp-per-(depth,row) scalar col-stride sum.
- **After**: int4 row-slice path when `span % 4 == 0` AND `K % 4 == 0` (row starts stay
  16B-aligned across rows) AND first slice aligned; scalar fallback otherwise.
- **Development bug (found by the harness, fixed with compute-sanitizer)**: identical
  int4-base-pointer bug as the 2D file — `(input + row_offset)` on an `int4*` parameter
  advanced 4x the intended bytes → illegal memory access on the 500^3 perf case.
  compute-sanitizer memcheck + an in-kernel bounds print localized it in one pass
  (byte offset exactly 4x the correct value); fix: re-derive `const int*` base before
  the int4 cast.
- **Bench**: same verdict class as 1d/2d. int4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (int4, K%4 + alignment gated); warp shuffles ✓; coalescing ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `span % 4 == 0` all-or-nothing gate is removed: the int4 kernel now
handles EVERY span >= 4 with the head over-read exclusion and the <4-column
scalar tail INSIDE the kernel (each warp sums its row segment as
floor-aligned int4 blocks, then scalar-adds just the edge columns it owns —
same launch, the 2-D+ rule). Aligned spans degenerate to the pure-int4
bulk (head/tail loops empty). K % 4 != 0 still takes the scalar kernel
(int4 row bases would fault, not merely slow).

Bench (500^3 = 500 MB, depth 11..498, all rows): aligned span 500 =
2.490 ms (196 GB/s); ragged span 498 = 2.419 ms (201 GB/s) — both at the
random-access-ish 3-D streaming ceiling, exact int sums OK. Harness PASS.
bench.cu added (both spans, exact-sum check).
