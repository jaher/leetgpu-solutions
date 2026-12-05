# Transcript — Top K Selection (LeetGPU #29, medium)

## Goal

Given a float32 array `input` of length N (up to 50M in the perf test, values
in [-1e6, 1e6]) and an integer k (100 in the perf test), write the k largest
values to `output` in **descending** order. Tolerance: atol 1e-5, rtol 0
(values compared exactly to 1e-5; ties don't matter). Signature:

```c
extern "C" void solve(const float* input, float* output, int N, int k);
```

Both pointers are device pointers. Upstream reference: `torch.topk(input, k,
largest=True).values`.

## Design

Constraints that shaped the design:

- N = 50M is too large to sort; we need selection, not sorting.
- k is tiny (100). A classic approach: per-thread top-k in registers, then a
  merge tree.
- Output must be *sorted descending*, so the selection structure must emit in
  order.
- The ordered-int trick: map float to a uint32 whose unsigned order matches
  float order (`iv ^ (iv>>31 ? 0xffffffff : 0x80000000)`), which lets us use
  integer `atomicMax`/integer max-scans on raw bit patterns.

Final design (v3), three phases:

1. **Per-thread top-k in shared-memory lists.** Each of `threads` threads
   scans `N/num_blocks/threads` elements with stride `blockDim.x` and keeps a
   descending-sorted list of length ≤ k in dynamic shared memory
   (`lists[tid*k .. tid*k+k)`), inserting only elements that beat the tail.
   Lists are padded with `-inf` to length k.
2. **Block tournament.** Each thread exposes its list head in `heads[tid]`.
   For k rounds: every thread scans all heads for the max (all threads compute
   the same max), thread 0 writes it out, thread 0 also picks the winner (the
   first tid whose head equals the max), that thread pops its head (shift left,
   pad `-inf`) and refreshes `heads[tid]`. Shared footprint:
   `threads*k + threads` floats.
3. **Single-block merge.** Block 0 loads all `num_blocks*k` candidates into
   shared memory and repeats the same max/remove loop k times (parallel max via
   `atomicMax` on shared `unsigned`, removal by thread 0).

Alternatives considered and rejected:
- **Global heap with atomicCAS replacement** (the standard `radixSelect`
  alternative): high contention on k shared slots, complex.
- **k passes of global max + mask-out**: O(k·N) = 5e9 reads, too slow.
- **Bitonic sort of all N**: pointless for k << N.

## Development

### Attempt 1 (v1): shared-memory insertion with per-thread `count` — broken and hung

First design kept the top-k list in shared memory and had each thread insert
into it guarded by `count` (a per-thread register). Two bugs, discovered with
a standalone repro (`/tmp/tkdbg3.cu`, mini kernel with N=512, k=8):

```
$ /tmp/tkdbg3
probe ran: 1
mini sync: no error
top: 33 19 -1 -1 -1 -1 -1 -1
```

Expected `36 35 34 ...`; got `33 19` — the per-thread `count` registers
diverged (each thread only counts elements *it* visits) while the shared list
was mutated by everyone: an uncoordinated multi-writer list. A second repro
with N=10000 (`/tmp/tkdbg_red2.cu` — actually the reduction kernel family)
and the real harness both hung; the harness run had to be killed (`ps` shows
`build/test_top-k-selection` at 99.9% CPU for 5 minutes).

Verdict: the cooperative insertion was unfixable as written — `count` had to
be either shared (racy) or the list had to be per-thread.

### Attempt 2 (v2): per-thread register lists + shared pool — shared-memory overflow

v2 gave each thread its own register list, then wrote *all* thread lists to
shared memory for a block merge:

```
ptxas error   : Entry function '_Z17topk_merge_kernelPKfPfii' uses too much
shared data (0x40004 bytes, 0xc000 max)
ptxas error   : Entry function '_Z17topk_block_kernelPKfiPfii' uses too much
shared data (0x20600 bytes, 0xc000 max)
```

Static shared arrays of `256 threads * MAX_K=128 floats` blew past the 48 KB
limit. Rejected: the pool can't live statically at that size.

### Attempt 3 (v3): tournament — mapping bug, then silent launch failure

v3 (the final structure) exposed only heads, keeping lists in *dynamic* shared
memory. Two further bugs surfaced, each caught by a dedicated repro:

**Bug A — inverted ordered-int mapping.** The harness failed at N=5, k=3:

```
top-k N=5 k=3: mismatch at [0]: got -inf, want 5 (err/tol = inf)
```

Debug sequence, each step a standalone .cu:

- `/tmp/tkv11.cu` (instrumented with markers):

  ```
  sync: no error
  top3: -inf -inf -inf | reached=111 winner=5 maxfound=-inf
  ```

  `winner=5` but `maxfound=-inf`: the max-scan never saw the 5 that was
  demonstrably in `heads[1]`.

- `/tmp/tkv12.cu` (build + single read): `heads1=5 lists3=5 reached=42` — the
  list build and head write are fine.
- `/tmp/tkv13.cu` (build + max-scan, no winner logic):
  `maxfound=-inf heads1=5` — the *scan* is what fails, not the data.
- `/tmp/tkv14.cu` (preloaded heads + scan): `max=-inf seen1=5 raw=5` — even a
  clean scan loop misses the value a direct read sees.
- `/tmp/tkv15.cu` (volatile read in scan): `max=5` — a `volatile` fixes the
  scan; ptxas was hoisting the loop-invariant `local_best` initialization
  against the dynamic shared window.
- Final root-cause pass (CPU-side C++ of the mapping, `/tmp/tkmap`):
  ```
  -1(1082130431) < 1e-30(-1918746016): BROKEN
  ```
  The xor masks were swapped: my mapping sent positive floats to *negative*
  signed ints and negatives to *positive* ints. The classic trick is correct
  only when compared as **unsigned**. Fix: use `unsigned` throughout
  (`__float_as_uint`, `atomicMax(unsigned*)`, `__uint_as_float`). Verified
  the corrected mapping on CPU: `-1e30 < -1e6 < -1 < 1e-30 < 1 < 1e30` all
  strictly increasing, roundtrip exact (±0 tie is harmless for max-scan).

**Bug B — silent launch failure at large shapes.** After the mapping fix,
N=5 passed but N=1048576 failed with `got 0, want 1e+06`:

```
top-k N=1048576 k=100: mismatch at [0]: got 0, want 1e+06 (err/tol = 1e+11)
```

Cause: the block kernel requested `256 threads * 100 * 4 + 1KB ≈ 103 KB` of
dynamic shared memory. A launch with oversized dynamic smem fails with
`invalid argument` *silently* unless `cudaGetLastError` is checked — verified
with `/tmp/tku.cu`:

```
200KB smem sync: no error
launch: invalid argument
```

(Sync reports no error; only the launch-status query reveals it.) Fix: shrink
`threadsPerBlock` by halving until `threads*(k+1)*4 <= 48KB`. The same class
of bug then hit the *merge* kernel at N=10000019 (153 blocks × k=100 × 4 =
61 KB pool); fixed by growing `elems_per_block` (fewer blocks) until the pool
fits. Neither launch error was checked inside `solve`; the harness caught
both as wrong-output.

## Verification

```
$ ./harness/test.sh top-k-selection
== top-k-selection
PASS
```

Harness: device output vs. CPU reference (sort descending, take first k) at
atol 1e-5 / rtol 0 over the upstream test shapes: {1,5,3,2,4} k=3;
{7,7,7,7} k=2; {42} k=1; descending 5→1 k=5; negatives; and random
[-1e6,1e6] at (N,k) = (1000,10), (1048576,100), (10000019,100),
(4194304,100), (50000000,100). Also checks the output is non-increasing.

Toolchain: nvcc 13.0 (`V13.0.88`), `-arch=sm_121`, NVIDIA GB10.

## Teaching pass

- **Ordered-int mapping is unsigned.** `iv ^ (iv>>31 ? 0xffffffff :
  0x80000000)` maps float order onto *unsigned* int order. Comparing it as a
  signed int silently inverts the ordering of positives vs. negatives — the
  scan then "finds" `-inf` as the max. If a max-scan returns the sentinel,
  suspect the mapping before suspecting the data.
- **Compilers can break max-scans over dynamic shared memory.** With plain
  reads, ptxas kept the loop-invariant seed in a register and the scan
  returned garbage on sm_121. A `volatile` read restored correctness. The
  tell: a direct `heads[1]` read in the same kernel saw the value the loop
  could not.
- **Oversized dynamic shared memory fails silently.** `cudaDeviceSynchronize`
  reports success; only `cudaGetLastError()` right after the launch shows
  `invalid argument`. Size-check your smem (48 KB default) before launch —
  the failure surfaces later as uninitialized outputs.
- **Selection, not sorting.** Per-thread top-k keeps only k elements per
  thread; the merge cost is O(k²·threads) per block and O((blocks·k)²) in the
  final merge — trivial next to touching 50M inputs k times.
- The winner-selection loop ("first tid whose head equals max") makes ties
  deterministic: exactly one thread pops per round, so equal values are
  emitted k times if they occupy k slots.

## Benchmark

GB10, PROBLEM.md perf shape (N=50,000,000 k=100); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**33.7240 ms**

## Efficiency sweep round 10 (2026-12-05)

Baseline re-measure: **33.7139 ms** (bench.cu at N=50M, k=100). One
per-call `cudaMalloc`/`cudaFree` of the ~50 MB block-candidate buffer.
Cached-workspace fix applied: re-bench **33.7195 ms — flat (NEGLIGIBLE)**;
the 33.7 ms is the selection compute, not allocation. Kept as hygiene
(zero risk, no regression). CUDA harness bar PASS.
