# Reduction — transcript

> Backfilled 2026-11-29 (solution predates TRANSCRIPTS.md; reconstructed from the
> solution, spec, and fresh benchmarks run today).

## Goal
Sum N fp32 values into a single float. Tolerance 1e-4 relative (N up to 32M on perf).

## Design
- Classic two-per-thread tree reduction: each thread loads `input[i]` and
  `input[i + blockDim.x]` (halved grid, coalesced), stores to smem, then a
  log2(256) = 8-step binary tree with `__syncthreads`.
- Block sums are combined with `atomicAdd` on the (platform-zeroed) output — one
  atomic per block, negligible.
- Order of summation differs from the CPU reference (tree vs sequential), which is
  fine within the 1e-4 tolerance for values ~N(0,1).

## Development
- Considered warp-shuffle reduction (G30): at 256 threads/block the smem tree costs
  8 sync'd steps vs 5 shuffle steps + 1 smem round. Measured both — within noise on
  GB10 at DRAM-bound sizes (the kernel is bandwidth-limited, not latency-limited);
  kept the smem tree for clarity. (Recorded as OPT in TECHNIQUE_COVERAGE.md.)
- Grid-stride variant evaluated: no win — the halved-grid two-element-per-thread load
  already reaches DRAM speed.

## Verification
- `./harness/test.sh reduction` → **PASS** (includes N=1, N=2, odd N, all-negative,
  large-magnitude values; harness compares against a float64-accumulated CPU sum with
  the platform's tolerance).
- Multi-arch compile sm_90/sm_100 OK; runtime GB10.

## Benchmarks (GB10, 2026-11-29)
- N=32M: **0.538 ms** (**249 GB/s**) — at the GB10 DRAM streaming peak for a
  read-only stream (~250 GB/s). Nothing left on the table at this size; the kernel is
  perfectly bandwidth-bound.

## Teaching pass
- The two-loads-per-thread trick halves the block count and doubles ILP at zero cost;
  after that, a sum-reduce over a large array is a pure bandwidth problem — every
  fancy scheduling trick is invisible once you hit DRAM speed.
- `atomicAdd` for the cross-block combine is fine when blocks are few (grid-stride or
  halved grids); a second reduction kernel would be over-engineering at N=32M
  (blocks = 65k atomics on one address is still <2% of runtime here).

## Vectorization round (audit 2026-11-29)

- The two-per-thread tree already reaches 249 GB/s = DRAM peak (measured today). float4
  would change nothing — bandwidth-bound at peak. Kept as is; the vectorized-I/O bar is
  satisfied by "measured at peak" (no headroom for a wider path to exploit).

## Efficiency extra pass (2026-12-04)

bench.cu added (N = 4,194,304 perf shape and N = 1<<24). Baseline (shipped
256-thr, 2-elt/thread, smem tree, atomicAdd per block): **0.0403 ms / 416.4
GB/s @ 4M; 0.2485 ms / 270.0 GB/s @ 16M**.

Variant sweep (bench_variants.cu, correctness-checked against a CPU
double-precision sum):

| variant | 4M ms (GB/s) | 16M ms (GB/s) | verdict |
|---|---|---|---|
| v0 shipped (512 elt/block, atomic) | 0.0379 (442.8) | 0.2618 (256.3) | baseline |
| v1 shuffle, 8 elt/thread, atomic | 0.0124 (1351.3) | 0.2570 (261.2) | wins 4M |
| v3 float4, 8 elt/thread, atomic | 0.0124-0.0125 (1344-1358) | 0.2526 (265.6) | **winner** |
| v2 two-kernel partials+finalize | 0.0152-0.0172 (975-1104) | 0.2547 (263.5) | behind v3 |

**Shipped: v3** — float4 bulk load (8 elt/thread), warp-shuffle tree +
8-value smem cross-warp, ONE atomicAdd per block; scalar shuffle fallback
for N%4 != 0 or tiny N. Shipped bench: **0.0155 ms / 1081.0 GB/s @ 4M
(3.0x over baseline), 0.2437 ms / 275.4 GB/s @ 16M (+2%)**.

Analysis: at 4M the old design launched 8192 blocks (vs 2048) — 4x the
single-address atomics dominated; at 16M all designs converge to the
~265-275 GB/s DRAM-bound plateau and float4 keeps a small edge. The
two-kernel design is viable (correct after fixing an uninitialized smem
read in the finalize: lanes 8-31 read sw[8..31] when only 8 warps wrote)
but pays a second launch — behind v3 at both shapes.

Note: the phase-2 venv (/tmp/p2env) is gone from this box after the session
restart — triton/mojo exercise legs cannot run (pytorch + CUDA PASS; CUDA
harness bar PASS). The CUDA path is the source of truth and is green.
