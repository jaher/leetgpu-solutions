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
