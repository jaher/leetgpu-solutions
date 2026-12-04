# Transcript — Prefix Sum (LeetGPU #16, medium)

## Goal

LeetGPU challenge 16: inclusive prefix sum (`output[i] = sum_{j<=i} input[j]`),
float32, N up to 250k (perf shape), values in [-100, 100). Tolerance
atol=rtol=**0.01** — deliberately loose because fp32 running sums over 250k
terms drift. Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

## Design

Two-level scan (Blelloch work-efficient):

1. `scan_kernel`: each block loads a 512-element chunk (2 per thread) into
   shared memory, up-sweep + down-sweep tree (work-efficient, O(n) ops),
   writes its chunk total to a `partials` array, and emits the chunk-local
   inclusive scan.
2. `scan_small`: one block scans the `partials` array (same tree; chunks ≤
   490 for the perf shape, fits in one 512-slot block).
3. `add_offsets_kernel`: each block adds `scanned_partials[block-1]` (the
   sum of all previous chunk totals) to its chunk's outputs.

Chunk = 2·BLOCK = 512 with BLOCK=256.

## Development

### Attempt 1: `int off` — truncation bug, found by per-chunk attribution

The harness failed at N=4096 (8 chunks):

```
prefix-sum N=4096: mismatch at [1638]: got -1.20636, want -2.06837 (err/tol = 21.1882)
```

Debug sequence (standalone repros with the exact solution kernels):

- `/tmp/psdbg.cu` (N=4096, all-ones): every index correct — the structure is
  right; the bug is data-dependent.
- `/tmp/psdbg2.cu` (harness fill): all errors are a **constant +0.4551** on
  affected elements — one wrong offset, not accumulation drift.
- `/tmp/psdbg9.cu` (per-chunk attribution): chunk 0 and chunk 2 perfect,
  chunks 1,3,4,5,6,7 all wrong. A *cumulative* offset error would corrupt
  every later chunk increasingly; a constant per-chunk delta that skips
  chunk 2 pointed at the offsets *array*, not the scan.
- `/tmp/psdbg3.cu` (chunk totals): `partials[i]` matches true chunk sums to
  fp32 rounding — scan_kernel is correct.
- `/tmp/psdbg4.cu`, `/tmp/psdbg5.cu` (`scan_small` on 2 and 8 values):
  exact inclusive scan.
- Re-reading `add_offsets_kernel`: `int off = ... offsets[blockIdx.x-1]` —
  an **int** holding a float. Every offset was truncated toward zero:
  −182.455 → −182, error 0.4551 exactly matching the observed delta. Chunk 2
  happened to survive because its true offset was near-integer.

Fix: `float off`. Retest:

```
$ ./harness/test.sh prefix-sum
== prefix-sum
PASS
```

### Variant benchmark (bench.cu, GB10 sm_121, N=250k fp32)

```
$ ./harness/perf.sh prefix-sum
Prefix-sum variants on GB10: N=250000 fp32
v0 two-level BLOCK=256 (solution)      0.0166 ms    120.3 GB/s
v2 Hillis-Steele + offsets             0.0164 ms    121.8 GB/s
v3 decoupled look-back                DEADLOCKED (spinning on non-resident predecessors; see transcript)
```

- **v0 two-level Blelloch (solution)**: 120 GB/s effective.
- **v2 Hillis-Steele**: same wall time (0.0164 vs 0.0166 ms) — the pipeline
  is launch-bound, not compute-bound.
- **v3 decoupled look-back (T38)**: deadlocked as written — 490 blocks spin
  on predecessors that are not yet resident (48 SMs), and my simplified
  version spun on blockIdx order without the atomic ticket. Removed from
  timing with the deadlock recorded as evidence; a correct look-back needs
  ticket-ordered publication + backoff (noted in OPTIMIZATION_TRICKS.md T38
  pitfalls).
- **Launch overhead quantified** (`/tmp/pslaunch.cu`):
  ```
  100 launches of empty<<<490,256>>>: 0.2655 ms total, 0.0027 ms each
  100x (3 launches): 0.7439 ms total, 0.0074 ms per triple
  ```
  7.4 µs of the 16.5 µs pipeline is pure launch overhead — a fused
  single-kernel variant (spin-flag offset handoff, drafted as
  `/tmp/psfused.cu`) was designed and rejected: it adds an in-place
  partials overwrite plus a cross-block spin for ~5 µs of upside on a
  16 µs pipeline, with meaningful correctness risk. Recorded as
  tried-and-rejected with that reasoning.

## Verification

```
$ ./harness/test.sh prefix-sum
== prefix-sum
PASS
```

Harness: N ∈ {1, 2, 3, 5, 255, 256, 257, 1000, 511, 4096, 250000}; CPU
reference accumulates in double; tolerance 0.01/0.01. The odd sizes bracket
the 512-chunk boundaries (255/256/257, 511, 1000).

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10. sm_90/sm_100
compile-verified (`./harness/multiarch.sh prefix-sum`).

## Teaching pass

- **The float-in-int trap** is exactly the kind of bug type-checking should
  catch and C++ lets through with a warning-free implicit conversion. The
  per-chunk attribution (which chunks failed) was the decisive diagnostic:
  constant delta + non-contiguous failures = the offsets array, not the scan.
- Blelloch (work-efficient) vs Hillis-Steele (step-efficient): at this size
  they tie because the pipeline is launch-bound — 3 kernels × 2.5 µs. The
  lesson is to measure where the time actually goes before choosing between
  algorithms that differ by less than the launch overhead.
- The loose 0.01 tolerance exists because fp32 sequential scans drift; the
  block-level tree keeps the drift bounded (log-depth adds pairs, so error
  grows with log N + chunk boundaries, not N).
- T38 (decoupled look-back) is the fastest scan pattern on paper and a
  deadlock on first contact — the ticket-order discipline in T38's pitfalls
  is not optional.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Same scan-structure reason as stream-compaction: the Blelloch tree stages 2-int-per-thread
  smem tiles; int4 grouping would break the tree's index math for no bandwidth win (the
  measured 120 GB/s is launch-bound at problem sizes, not load-width-bound).
- **Checklist**: vectorized I/O — rejected (scan structure, launch-bound) ✓; smem scan ✓.

## Efficiency extra pass round 2 (2026-12-04)

bench.cu added (N = 250,000 perf shape). Baseline: **0.1783 ms / 11.2 GB/s**
— the transcript already flagged launch-bound; the dominant term turned out
to be the per-call `cudaMalloc`/`cudaFree` of the partials buffer (the
round-01 softmax/rms pathology, predicted by the supervisor).

Variant sweep (bench_variants.cu, correctness-gated against a double-
precision running sum at the harness tolerance 0.01/0.01, harness data
class [-100,100)):

| variant | N=250K ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (per-call malloc/Free) | 0.1731-0.1738 (11.5-11.6) | baseline |
| **v1 cached partials workspace** | **0.0188-0.0192 (104-111)** | **winner, 9.0x** |

**Shipped: v1** — static partials buffer grown on demand. Shipped bench:
**0.0186 ms / 107.4 GB/s @ 250K (9.6x over baseline)**.

Gate notes (the gate earned its keep three times here): (1) my first gate
used 1e-3 tolerance with N(0,1) data and flagged the shipped kernel — the
challenge tolerance is 0.01/0.01 with [-100,100) data; loose data-class
alignment fixed the false positive. (2) A hand-copied scan_kernel in the
variant bench had `int t = temp[ai]` (float truncated to int — copied from
the int-based scan_small) — garbage output, caught by the gate. (3) The
same truncation in the bench's scan_small copy — caught again.

Design-cap note: the two-level scan handles chunks <= 512 (scan_small is a
single 512-wide block) = N <= 262,144. The harness's largest shape (250K)
fits; at N=16M the second level would need a recursive scan (out of scope
for this pass — the bench's 16M row was removed after the gate showed
wrong results beyond the cap, exactly as the design predicts).

Proposal (b) T38 decoupled look-back (single kernel) not pursued: with the
malloc pathology removed the 3-launch structure measures 0.0186 ms —
launch overhead is no longer the binding constraint at the perf shape.
