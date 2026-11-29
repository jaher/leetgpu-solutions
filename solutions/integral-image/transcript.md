# Integral Image — transcript

## Goal
Summed area table over an H×W fp32 image (row-major): `output[i][j]` = sum of
`input[0..i][0..j]`. H, W up to 16,384; perf shape 8192×8192 (64M floats, 256 MB).

## Design (shipped)
Two coalesced passes:

1. **Row scan** — one warp per row (8 rows per 256-thread block). Lanes stride the row
   by 32 (each step reads/writes a coalesced 128 B line), a 5-round `__shfl_up_sync`
   inclusive scan plus a lane-0-carried running total writes each element. No smem, no
   `__syncthreads`. The tile loop condition depends only on the tile base, so all lanes
   iterate in lockstep; the partial tail tile (W % 32) is one element per lane.
2. **Column scan** — one thread per column. Consecutive threads own consecutive
   columns, so each row step reads/writes a contiguous 1 KB line — fully coalesced
   despite the column-oriented traversal. Each thread keeps a sequential running sum
   down its column; the dependent-add chain is hidden by load pipelining.

Total traffic: 4 × 256 MB (row pass r+w, column pass r+w) ≈ 1.07 GB.

## Development (failures and fixes)
- **Block-per-row Hillis-Steele row scan (first cut): 5.87 ms.** One block per row,
  256 threads each owning a W/256 chunk, 20-round double-buffered Hillis-Steele over
  the per-thread partials for the chunk bases. Correct but sync-bound: 32 KB rows give
  tiny blocks and the 20 `__syncthreads` dominate. The warp-per-row rewrite (no smem,
  5 shfl rounds, 8 rows/block) cut it to **2.75 ms** (187 GB/s).
- **Warp-divergent last tile (correctness).** The first warp version tested the tile
  condition per lane (`j + 31 < W` with `j = lane + 32k`), which is not uniform in the
  final strided tile: lanes exited the loop at different tile counts, so columns in the
  last tile were skipped by their owning lane and the running carry desynced (caught by
  the 5×257 case — row 0's column 256 wrong by 241). Fix: iterate over the tile base
  (`base + 32 <= W`, uniform across the warp) and handle W % 32 as one lockstep tail
  element per lane.
- **Column scan parallelism checked.** One thread per column is only 8192 threads
  (32 blocks), yet it measures 2.5 ms (205 GB/s) — the coalesced 1 KB per-step lines
  and load pipelining keep the memory system busy; a 512-block chunked variant with
  carry fixup measured the same (2.55 ms) before its fixup cost, so the simple
  version ships.

## Verification
- `./harness/test.sh integral-image` → **PASS**: the statement's 3×3 example (exact),
  1×1, 1×7, 7×1, 5×257 and 257×3 (partial tiles both orientations, W > 256 chunk
  boundary), 64×64 random, perf shape 8192×8192. Tolerance scales with table size
  (sums reach ~2.7e10).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral: shuffles + streaming).

## Benchmarks (GB10, 2026-11-29, H=W=8192, best of 5)
- block-per-row + 20-round Hillis-Steele: **8.26 ms** end-to-end (130 GB/s)
- warp-per-row shuffle scan (shipped): **5.02 ms** — **1.65x**, 1.07 GB at 214 GB/s
  (row pass 2.75 ms / column pass 2.5 ms), ~93% of the ~231 GB/s DRAM streaming peak
  across four full-size passes.
- **Checklist**: coalescing ✓ (both passes contiguous per step); warp shuffles ✓
  (row scan); vectorized I/O — evaluated: the row pass could take float4 (W%4 gate)
  but 214 GB/s overall leaves no meaningful headroom; smem — evaluated and rejected
  (the Hillis-Steele variant that used it was the slow one); column chunking with
  carry fixup — measured 2.55 ms vs 2.5 ms, rejected.

## Teaching pass
- A 2D prefix sum is two 1D scans; the art is keeping BOTH passes coalesced. The
  column pass looks hostile (stride-W) but assigning columns to consecutive threads
  makes every step contiguous — no smem transpose needed.
- Warp-scan beats block-scan when rows are long and blocks are few: 5 `shfl` rounds
  with zero barriers beat 20 `__syncthreads` by 2.1x at the same arithmetic.
- A loop-carried warp reduction (here: the running total) must advance in lockstep.
  Any per-lane loop condition (`j + 31 < W`) breaks the invariant — express loop
  bounds in the lane-independent quantity (tile base) and keep the tail as its own
  uniform-step region.
