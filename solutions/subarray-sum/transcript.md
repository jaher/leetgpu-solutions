# Transcript — Subarray Sum family (LeetGPU #47/#48/#49, medium)

*The three variants share one reduction design; this transcript covers the
family. #48/#49 point here for the shared discussion.*

## Goal

Sum a rectangular range of an int32 array, inclusive bounds, exact integer
result in a pre-zeroed size-1 buffer:

- #47: `sum input[S..E]` over flat N (perf: N=100M, S=17651, E=98765431)
- #48: `sum input[S_ROW..E_ROW][S_COL..E_COL]` over N×M row-major
  (perf: 10000², nearly the whole array)
- #49: same over N×M×K (perf: 500³, depths 11..498)

```c
extern "C" void solve(const int* input, int* output, int N, int S, int E);
extern "C" void solve(const int* input, int* output, int N, int M, int S_ROW, int E_ROW,
                      int S_COL, int E_COL);
extern "C" void solve(const int* input, int* output, int N, int M, int K, int S_DEP, int E_DEP,
                      int S_ROW, int E_ROW, int S_COL, int E_COL);
```

## Design

Warp-per-row reduction (T37) for the 2D/3D shapes; grid-stride +
warp-shuffle for the flat shape:

- **#47**: threads grid-stride over [S, E], register accumulate, shuffle
  reduce, warp-leader `atomicAdd`. 1024-block cap.
- **#48**: one warp per subarray row; lanes stride the column range
  (coalesced), shuffle-reduce, lane 0 atomicAdd. 8 warps/block.
- **#49**: one warp per (depth, row) pair, grid-stride over the pair space
  (any depth count maps cleanly); same column walk.

Integer atomics are order-independent (associative, no rounding), so no
determinism concerns.

## Development

First try passed all three harnesses:

```
$ ./harness/test.sh subarray-sum 2d-subarray-sum 3d-subarray-sum
== subarray-sum
PASS
== 2d-subarray-sum
PASS
== 3d-subarray-sum
PASS
```

Variant exploration (per PERFORMANCE.md): the reduction skeleton ranking
(float4 > shuffle > shared-tree, from solutions/dot-product/transcript.md)
applies to #47; for the 2D/3D shapes rows are ≤10000 columns and the
warp-per-row walk already streams coalesced. The sub-ranges in the perf
shapes are large and contiguous, so there is no irregular access to fix.
Tensor cores: not applicable (integer sums). Shared-memory tiling: no reuse
(each element read once).

A subtle scale note: #47's perf sum is ~98.7M values in [1,11] ≈ 5.4e8 —
fits int32 (2.1e9) with margin; the harness verifies against a long-long
reference to catch overflow if the range were larger.

## Verification

```
$ ./harness/multiarch.sh subarray-sum 2d-subarray-sum 3d-subarray-sum
(all six checks OK)
```

Harness: exact small cases (single element, full range, negatives, single
row/depth slice) plus the three perf shapes; integer equality against a
long-long CPU sum.

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10.

## Teaching pass

- Same skeleton, three signatures: the logical dimensionality changes only
  the *index math*, never the reduction. #48's warp-per-row and #49's
  warp-per-(depth,row) are the same kernel with a different row count.
- The inclusive bounds (S..E, not S..E−1) are the classic off-by-one; the
  single-element case (S==E) and single-row slices pin it down.
- int32 overflow is a real correctness edge on 100M-element sums — the
  upstream generator keeps values in [1,11] precisely so the answer fits;
  worth checking whenever a challenge sums many ints.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar grid-stride int sum over [S..E] + warp-shuffle reduce + atomicAdd.
- **After**: int4 path when `len % 4 == 0` and `[S..E]` starts 16B-aligned; scalar fallback.
- **Bench** (32M ints, 128 MB, 50 iters): scalar **0.567 ms** (237 GB/s) vs int4 **0.570 ms**
  (235 GB/s) — tie at DRAM peak; int4 does 4x fewer load instructions at equal throughput,
  kept per the vectorized-I/O mandate.
- **Checklist**: vectorized I/O ✓ (int4, alignment-gated); warp shuffles ✓ (pre-existing);
  coalescing ✓; tensor cores n/a; smem n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`len % 4 == 0` → int4, else the ENTIRE range
scalar) is replaced by bulk+tail fused into the SAME kernel: the int4 path
ALWAYS runs over the largest aligned int4 chunk inside [S, E] (S % 4 == 0,
len >= 4), and threads scalar-add the remaining <4 elements at the END of
the range in the same launch (the range sum is order-independent, so bulk
and tail atomicAdd in any order). A ragged range no longer downgrades the
whole sum to scalar; the misaligned-start case (S % 4 != 0) still takes
the plain scalar kernel — int4 there would fault.

Bench (N=100M; perf range S=17651 — misaligned start, scalar path as
before; full-range ragged; and the new aligned-ragged S=17652,
len%4!=0): 2.154 ms (183 GB/s) misaligned; 1.725 ms (232 GB/s) ragged-full;
1.810 ms (218 GB/s) aligned-ragged (int4 bulk + ≤3-element fused tail).
Harness PASS (exact int sums). bench.cu added (re-zeros the atomicAdd
target per timed run).
