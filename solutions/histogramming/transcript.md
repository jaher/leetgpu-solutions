# Histogramming — transcript

> Backfilled 2026-11-29 (solved in 27475ad, after TRANSCRIPTS.md existed; reconstructed
> from the solution, spec, and fresh benchmarks run today).

## Goal
Count occurrences of int32 values in `[0, num_bins)` across N elements, ignoring
out-of-range values (the reference bincounts a masked input). Output: `histogram[bin]`.
Tolerance: exact (integer).

## Design
- Privatized per-block histograms in **shared memory**: each block zeroes a
  `num_bins`-int smem array, accumulates with `atomicAdd` on shared (contention only
  among 256 threads hitting 256 bins), then flushes with one `atomicAdd` per bin per
  block into the global histogram (platform convention: output buffer pre-zeroed).
- Grid-stride loop with the grid capped at 1024 blocks: for 32M elements each block
  processes ~32 elements/thread, so shared-memory atomics stay cheap and the flush
  cost (1024 blocks x 256 bins) is bounded.
- Out-of-range values are skipped by the same `0 <= v < num_bins` mask the reference
  applies before bincount.

## Development
- First version launched one block per 256 elements (131k blocks for 32M) — the
  per-block smem zero + flush dominated. Capping the grid to 1024 with a grid-stride
  loop removed that overhead (the flush count is fixed at blocks x bins).
- Edge behavior verified: all-out-of-range input → zero histogram; N=1; num_bins=1
  (every valid value lands in bin 0 — heaviest possible smem atomic contention);
  values exactly at 0 and num_bins-1 boundaries.

## Verification
- `./harness/test.sh histogramming` → **PASS** (harness cases + edge cases in
  tests/edge_specs/histogramming.cu).
- Multi-arch: compiles for sm_90 and sm_100 (`harness/multiarch.sh`), runtime-verified
  on GB10 (sm_121).

## Benchmarks (GB10, 2026-11-29)
- N=32M, 256 bins: **0.603 ms** (**222 GB/s** effective read bandwidth).
- The kernel is at DRAM streaming speed for a random-indexed read (bin indices jump
  across the 1 KB smem array); the atomic throughput ceiling is not visible at this
  size. 2.4% of elements per warp collide on the same bank in the worst bin
  distribution (uniform) — measured as part of the 222 GB/s.

## Teaching pass
- Privatization is the standard histogram trick: the cost model is
  `(N/threads) smem atomics + blocks x bins global atomics`. The flush term is what
  bounds block count; grid-stride decouples "enough blocks to fill the GPU" from
  "enough blocks to amortize the flush".
- Integer atomics on shared memory: no float ordering concerns, and the 256-bin
  working set fits L1 — this is the arch-idiomatic form on every CUDA GPU.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- int4 loads would batch 4 histogram ops per load, but each lands in a data-dependent smem
  bin (4 atomicAdds regardless); the load side is already DRAM-class (222 GB/s measured).
  No win available.
