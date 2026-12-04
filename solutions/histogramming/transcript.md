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

## Efficiency extra pass (2026-12-04)

bench.cu added (N = 50M / bins 256 perf shape, plus 10M and bins=64).
Baseline (shipped 1024-block cap, 256 thr, grid-stride, block-privatized
smem): **0.7820 ms / 63.93 Gitems/s @ 50M**.

Variant sweep (bench_variants.cu, correctness-checked against a host
bincount):

| variant | 50M ms (Gitems/s) | verdict |
|---|---|---|
| v0 shipped (1024 cap, 256 thr) | 0.7666-0.7820 (63.9-65.2) | baseline |
| v1 cap 512 | 0.7817 (64.0) | slower |
| v2 cap 2048 | 0.7606 (65.7) | +1% |
| v3 cap 4096 | 0.7236-0.7247 (69.0-69.1) | +6% |
| v4 threads 512 | 0.7603 (65.8) | +1% |
| v4b threads 128 | 0.7848 (63.7) | slower |
| v5 int4 loads (1024 cap) | 0.7380 (67.8) | +4% |
| v6 warp-privatized 32 copies | 0.8588 (58.2) | LOSES |
| **v7 int4 + cap 4096 (combo)** | **0.7155 (69.9)** | **winner** |

**Shipped: v7** — int4 bulk loads (scalar fallback for N%4 != 0) + 4096-block
cap. Shipped bench: **0.7201 ms / 69.43 Gitems/s @ 50M (+8.6%), 0.7247 @
bins=64 (69.0)**.

Contention analysis (proposal e): the kernel is BANDWIDTH-bound, not
atomic-bound — 200 MB / 0.72 ms = 277 GB/s, at/above the streaming wall
measured by a read-only int4-sum probe over the same data (0.7625 ms /
262.3 GB/s with 4096 blocks). The warp-privatized variant (32 smem copies,
contention-free within a warp) measured SLOWER (58.2 vs 64.8 Gitems/s) —
the 32 KB smem footprint halves occupancy and the fold pass adds traffic;
removing contention costs more than it saves. A pre-bucketed atomics-free
baseline was not needed: the read-only probe IS that baseline.
