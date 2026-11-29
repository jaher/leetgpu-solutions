# Row-wise Argmax — transcript

## Goal
Per-row argmax of a (B, V) fp32 matrix; ties resolve to the SMALLEST column index; output
int32 (B,). Perf shape B=256, V=128,000 (128 MB read).

## Design (shipped)
One warp per row: lane-strided coalesced scan with a per-lane running (value, index) pair
using strict `>` (the first index of a tied max survives), then a 5-round shuffle fold
carrying the pair — on equal values take the smaller index. Lane 0 writes the int.

## Development
- Tie semantics verified explicitly: a duplicated-max case (cols 10 and 900 both 20.0)
  and an all-zeros case (every column ties) pin the smallest-index rule.
- Grid-stride over rows with a capped 4096-block grid (256 threads = 8 warps → 32 rows
  per block iteration).
- Edge shapes: B=1 V=1 (single element → index 0), V=2, V=255 (odd), all-negative rows.

## Verification
- `./harness/test.sh row-argmax` → **PASS** (example case with an explicit tie, 9 cases).
- Multi-arch: compiles sm_90a/sm_100a/sm_121; runtime-verified on GB10.

## Benchmarks (GB10, 2026-11-29, B=256 V=128000, 50 iters)
- thread-per-row (naive): **13.62 ms** (10 GB/s) — each thread walks a full 512 KB row
  serially; 256 threads can't hide the latency.
- warp-per-row (shipped): **0.571 ms** (229 GB/s) — **23.84x**, at DRAM streaming peak.
- **Checklist**: coalescing ✓ (lane-strided); warp shuffles ✓ (pair fold); vectorized I/O —
  evaluated: lane-strided rows could take float4 (V%4 gate) but 229 GB/s is already at the
  GB10 DRAM peak — no headroom (same verdict class as reduction).

## Teaching pass
- Argmax with a tie rule is a (value, index) lexicographic reduction: keep the pair in
  registers and fold with a custom comparator (`ov > best || (ov == best && oi < besti)`).
  The strict-`>` scan makes every lane's local winner the smallest tied index, so the fold
  comparator only needs the equality case for cross-lane ties.
- The naive thread-per-row kernel is 24x off — not from bandwidth but from parallelism:
  256 threads for a 128 MB problem leaves the GPU 99% idle. The warp-per-row shape gives
  each row 32-way parallelism and the whole matrix 8192 warps.
