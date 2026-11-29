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
