# Scatter Add — transcript

## Goal
`output[index[n]] += src[n, :]` for all n (torch `index_add_` along dim 0). The output
buffer arrives uninitialized — the reference zeroes it first, so the solve must zero it
before accumulating. Perf shape N=1M, D=128, M=50k (128M adds, 512 MB src read).

## Design (shipped)
Two kernels: (1) grid-stride zero of M*D; (2) one thread per (n, d) — coalesced src reads,
`atomicAdd` on `output[index[n]*D + d]`. fp32 atomics are exact per-op; accumulation-order
differences vs the CPU reference are within the 1e-4 tolerance.

## Development (variant measurement)
- **Row-threads variant** (one thread per source row, sequential D loop — fewer index
  reads, better src locality): measured **16.63 ms** at the perf shape — **0.41x** of the
  shipped design. The serial 128-deep dependent-atomicAdd chain per thread kills it
  (each thread queues 128 atomics on the same cache line; the (n,d) layout spreads the
  atomics across 128 lines and 128M threads' worth of ILP).
- **Shipped (n,d)-threads**: **6.77 ms** at N=1M D=128 M=50k. The atomic throughput on
  the 25.6 MB output (L2-resident-ish at 24 MB L2 + 16 MB SLC on GB10) is the roofline;
  src reads are fully coalesced.
- Hot-row case (1024 rows all landing on one destination, D=8): passed — max contention
  on 8 floats is exactly what fp32 atomics absorb.

## Verification
- `./harness/test.sh scatter-add` → **PASS** (example with explicit accumulation, the
  garbage-initialized-output requirement, no-receiver rows → zero, hot row, 9 cases).
- The harness spec deliberately fills the output with garbage before solve — catching any
  implementation that relies on platform pre-zeroing (this problem's reference zeroes
  internally).
- Multi-arch: compiles sm_90a/sm_100a/sm_121; runtime-verified on GB10.

## Benchmarks (GB10, 2026-11-29)
- (n,d)-threads (shipped): **6.77 ms**
- row-threads: **16.63 ms** (rejected — 0.41x)
- **Checklist**: coalescing ✓ (src reads); atomics ✓ (fp32, the correct primitive for
  index_add); vectorized I/O — evaluated: the scatter side is data-dependent (no vector
  grouping possible); the zero pass could take float4 but is <5% of runtime. Rejected as
  second-order.

## Teaching pass
- For index_add-shaped scatters, the thread-per-element layout beats thread-per-row by 2.4x
  precisely because atomics want parallelism, not locality — the opposite of the usual
  coalescing intuition. The serial per-row atomic chain is a latency problem disguised as
  a bandwidth problem.
- The uninitialized-output trap: torch's `index_add_` semantics include the zeroing when
  written as `output.zero_(); output.index_add_(...)` — a solve that assumes platform
  pre-zeroing silently accumulates onto garbage. The harness spec fills the output with
  garbage on purpose.

## Round-26 (2026-12-12, group by destination: 4.620 -> 3.355 ms, -27.4%)

**Phase attribution first.** `solve()` is 4.7332 ms and splits as
`zero 0.1334 | scatter 4.6423` — the zero pass is 2.8%, and `cudaMemsetAsync`
measured +0.4% against it, so the zero pass is already optimal and is not the
lever. Decomposing the scatter by removing one thing at a time:

| variant | ms | what it isolates |
|---|---|---|
| reads only (src + out read, no scatter write) | 2.7672 | the compulsory src read |
| + scattered plain store | 3.9305 | the random-write penalty (+1.1633) |
| + `atomicAdd` instead of store | 4.6337 | the atomic RMW (+0.7032) |

So of 4.63 ms: **60% is the src read** (512 MB at 185 GB/s = 74% of the wall,
and compulsory — every element is read once), **25% is the scattered WRITE
pattern**, **15% is the atomic RMW**. The write pattern is the reducible part.

**The fix: sort the source rows by destination before scattering.** With
uniform-random indices over M=50000 rows, consecutive threads hit random output
rows; sorting makes them hit consecutive ones. A counting sort over M bins
(destinations are in `[0, M)`) costs:

| phase | ms |
|---|---|
| `hist_kernel` (atomicAdd per-bin count) | 0.0407 |
| `scan_kernel` (ONE thread, M serial adds) | 0.5981 |
| `place_kernel` (per-bin cursor, emit ord/dstrow) | 0.0572 |
| **total sort** | **0.696** |

against **2.107 ms saved** by the grouped scatter (4.5637 -> 2.4572 in the
isolated A/B). End to end: **4.6201 -> 3.3554 ms (-27.4%)**, mean of 3 runs
each under the bench lock.

**The scan is deliberately SERIAL, and that is a measured decision.** The
two-level scan that won -43% on hamming-top-k is **6.8x SLOWER here** (4.04 ms
vs 0.60 ms at SEG=8; 5.22 at SEG=32). The reason is table size: hamming's is
16 MB and latency-bound at 13% of the wall, while this one is 200 KB and
already bandwidth-bound — 50000 dependent register adds is ~0.033 ms of ALU,
so the 0.598 ms is the memory it streams. **The trick does not transfer;
measure the table before reaching for it.**

**Accumulation order changes, which is safe here.** The source already
documents that fp32 atomic ordering differences are within the 1e-4 tolerance.
This is the opposite of a chaotic recurrence, where association is the binding
constraint (kimi-delta-attention, round-22 p04).

**Correctness.** 0 of 6,400,000 cells over the `1e-4 + 1e-4*|ref|` bar at the
perf shape, and 0 bad cells on every spec case: {1,1,1}, {2,3,4}, {16,4,4},
the hot-row max-contention case {1024,8,16, mode=1}, {32,32,8}, {100,30,7},
{255,64,300}, {512,128,64}, {4096,256,1000}. Worst absolute error 5.3e-05 on
the hot-row case (all 1024 rows to one destination — the most reordering).

**The bug that cost the most time here, and it is a harness defect, not a
kernel bug.** `solution_sm121.cu` was a standalone **copy** of the two-kernel
design rather than `#include "solution_common.cuh"`, so the restructure had
**no effect on the GB10 build**: the probe measured -28.7% and `solve()`
measured 0% until the include was added. The gate passed either way, because
the stale copy was still correct. Five sm121 files lack the include; four are
legitimate (fused-gate-up-silu, gemm, matrix-multiplication define genuinely
arch-specific kernels), but **row-argmax's is byte-identical to common** and
scatter-add's was stale. Both now include it.

**Two probe bugs recorded because both looked like real results:**
1. A "sorted order" probe measured **-100%** — it was an **illegal memory
   access**. The `order` array held SOURCE indices (0..N-1) but the kernel used
   it as a DESTINATION row, writing past the 25.6 MB output. The unsorted case
   did not fault because `idx[n] < M` by construction. Same class as the
   round-23 fused-gate-up-silu race: a benchmark can be measuring a fault.
2. A pre-sorted probe measured **0.0000 ms** with no error reported, because
   the timing loop swallowed the async fault. **Always check
   `cudaGetErrorString(cudaDeviceSynchronize())` after a timed region.**

Harness PASS (cuda leg). Phase-2 legs fail on the unmodified baseline
identically (`/tmp/p2env` absent after the Dec 10 outage) — pre-existing.
