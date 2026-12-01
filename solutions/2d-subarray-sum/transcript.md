# Transcript — 2D Subarray Sum (LeetGPU #48, medium)

Family solution — the kernel and design discussion are shared with
solutions/subarray-sum/transcript.md (#47/#48/#49 use one reduction design).
This problem's specific shape: N×M row-major, warp-per-row over columns
[S_COL..E_COL], rows [S_ROW..E_ROW]; 8 warps/block.

```
$ ./harness/test.sh 2d-subarray-sum
== 2d-subarray-sum
PASS
```

Cases: 3×3 sub-block, full 2×2, single element (1×2 array, cols [1..1]),
and the 10000² perf shape. Verified on GB10 (sm_121), nvcc 13.0; sm_90 and
sm_100 compile-verified.

## Vectorization round (audit 2026-11-29)

- **Before**: warp-per-row scalar col-stride sum.
- **After**: int4 row-slice path when `span % 4 == 0` AND `M % 4 == 0` (every row segment
  16B-aligned) AND first segment aligned; scalar fallback otherwise.
- **Development bug (caught before commit)**: the first version cast the row base with
  `input` already typed as `int4*` — `(input + row*M)` advanced `row*M*16` bytes instead of
  `row*M*4`, an OOB read 4x past the row. Caught by compute-sanitizer memcheck on the 3D
  sibling (which crashed in harness), fixed by re-deriving the int base
  (`(const int*)input + row*M`) before the int4 cast. The 2D harness happened to pass
  because its int4-path cases stayed inside the allocation — a lesson in not trusting
  PASS without an address-level check on pointer-cast kernels.
- **Bench**: same verdict class as 1d (DRAM-bound; instruction-count win at equal
  throughput). int4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (int4, M%4 + alignment gated); warp shuffles ✓; coalescing ✓.

## Deep optimization round (audit 2026-11-30)

Perf shape 10000x10000 int32 (400 MB), rows 0..9998, cols 1..9999.
Baseline: **1.943 ms (206 GB/s)** — the aligned-int4 fast path never ran at
this shape (span 9999 % 4 != 0 and the span start is not 16B-aligned), so
solve() fell back to the scalar kernel.

Variants: 4x-int4 ILP per lane over the floor-aligned blocks + head-column
exclusion + scalar tail: **1.687 ms (237 GB/s, 15%)**, warps/block sweep
4/8/16 all within 1.685–1.700. Debugging note: the first cut double-counted
column 0 (int4 index c4base covers [c4base·4, c4base·4+4) which includes
columns before S_COL) — caught by the bench's full-value check, fixed by
subtracting the head columns per row.

Phase-2 languages: **Triton** BLOCK_C sweep 1024→4096 flat at 2.04–2.16 ms
(kept 2048/w8 at 2.05); **PyTorch** int32 accumulation 9.15 → 2.15 ms (4x;
int64 exact for the spec's value ranges — the perf case sums to ~6.6e8).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The remaining `span % 4 == 0` all-or-nothing gate is removed: the
floor-aligned int4 kernel (int4 bulk + head over-read exclusion + <4-column
scalar tail, all INSIDE the kernel — the edge elements are handled by the
threads that own them, same launch) now serves EVERY span >= 4. A perfectly
aligned span degenerates to the pure-int4 bulk (head/tail loops empty), so
the old aligned-only f4 kernel is deleted; ragged spans no longer even
appear to have a scalar-downgrade branch. M % 4 != 0 still takes the
scalar kernel (int4 row bases would fault, not merely slow).

Bench (perf shape 10000x10000, rows 0..9998, cols 1..9999 — ragged span,
the previously-scalar case): 1.763 ms (227 GB/s), unchanged from the
unaligned-kernel round (this shape already took the int4+tail path). The
change is structural: the aligned-span branch and its gate are gone.
Harness PASS. bench.cu unchanged.
