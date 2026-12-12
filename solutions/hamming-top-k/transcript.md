# Hamming Top-K Search — transcript

## Goal
N 256-bit codes (8×int32 each); output the indices of the k codes with smallest Hamming
distance to a 256-bit query, sorted ascending by distance, ties by ascending index
(reference score = `dist*N + index`, top-k smallest). Perf shape N=4,000,000, k=128
(128 MB of codes).

## Design (shipped)
Deterministic counting sort in three device-side passes — no host fold, no cross-space
staging:

1. **hist** — one block per 256 codes: smem 257-bin histogram (smem `atomicAdd` over the
   block's chunk) flushed to a global `[block][bin]` table (16 MB at N=4M).
2. **scan** — one 257-thread block folds the table: thread `b` sums its bin's column over
   all blocks, a single thread exclusive-scans the 257 totals into `bucket_start`, then
   each thread walks blocks in order emitting `place_start[c][b] = bucket_start[b] +
   Σ_{c'<c} counts` — the stable placement base.
3. **place** — one thread per code: rank = `place_start[block][d] + tie`, where the tie
   offset (same-distance predecessors within the block, in index order) comes from
   `__match_any_sync` warp grouping — intra-warp rank = `popc(mask & lanemask_lt)`, the
   warp leader stores the warp's per-bin count in smem, and the cross-warp part is 7 smem
   reads of earlier warps' rows. Every rank in [0,k) is written exactly once, straight to
   `output`.

Distances are recomputed per pass (`__popc` of XOR over 8 words — hardware popcount vs the
reference's 32-step bit loop); global traffic dominates, compute is free.

## Development (failures and fixes)
- **Bitonic chunk design — the original bug.** The first design (chunk-local bitonic
  top-k lists + single-block k-way merge) produced intermittent duplicate indices in the
  output with holes (`got 0`) — a data-dependent ordering failure that could not be
  reproduced in isolation. Debugging was badly sidetracked for most of the session: the
  per-arch file `solution_sm121.cu` had been created by *copying* the original design
  inline, while the successive fix attempts were written into `solution_common.cuh` —
  which nothing compiled. `harness/test.sh` prefers `solution_sm121.cu`, so **every
  harness run was still testing the original bitonic design**. All the observed
  "cross-kernel visibility anomaly" evidence (fprintf perturbation sensitivity, syncs and
  fences changing nothing, stale-zero histograms) was that old design's merge failing
  under per-run-different filler data, not a memory-consistency problem. The boxed
  lesson: when fix attempts in file A don't change the harness result, verify which file
  the harness actually compiles before hypothesizing hardware bugs.
- **Self-contained single kernel (dead end, but revealing).** A one-kernel design where
  every block re-scanned ALL N codes to build its own bucket bases was written and
  verified correct in isolation (per-code ranks match a CPU reference exactly), but it is
  O(blocks × N) — 1,232 ms at N=4M (15,625 blocks × 4M popc-scans = 62.5 G distance
  recomputations). Correct but quadratic; kept only as the correctness oracle.
- **3-pass counting sort** brought the total to 4.47 ms (hist 0.62 | scan 0.93 | place
  2.94).
- **Tie rescan was the bottleneck.** `place` computed each thread's tie offset by
  scanning its block's predecessor rows (avg 128 row reads/thread → ~16 GB of L2 traffic
  → 2.9 ms). Replaced with `__match_any_sync` warp grouping (intra-warp popcount rank +
  leader-written per-warp smem counts + 7-read cross-warp sum): place dropped to
  **0.58 ms**, total **2.14 ms**.
- **Dead-warp smem garbage.** The first `__match_any_sync` version left `s_wc[warp][bin]`
  uninitialized for warps whose lanes are all out of range (N % 256 ≠ 0 tail block);
  later warps summed those rows and got garbage counts (caught by the pow2 edge case,
  `got 42 want 26`). Fix: zero the smem table before use. Lesson: partially-empty tail
  blocks turn "rows nobody writes" into real reads.
- **OOB tail threads.** Threads with `j >= N` must neither read code rows nor contribute
  distance -1 groups into counts; guarded both.

## Verification
- `./harness/test.sh hamming-top-k` → **PASS** (example, tie-cutoff, k1, k=N, identical,
  not-query, single-bits, tie-straddle, pow2, non-pow2, realistic N=10000 k=1024), 10/10
  consecutive runs green after the final design.
- Per-stage standalone verification during debugging: distance kernel vs CPU
  (`__builtin_popcount`) 0/10000 mismatches; smem histogram totals exact under
  contention; per-code GPU rank vs CPU reference rank exact.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (the counting sort is arch-neutral — no
  tensor-core or cp.async path applies to a popcount/histogram problem).

## Benchmarks (GB10, 2026-11-29, N=4,000,000 k=128, best of 5)
- bitonic chunk + single-block merge (original): intermittent wrong answers, not shippable.
- self-contained O(blocks×N) rescan: **1,232 ms** — correct but quadratic in blocks.
- 3-pass counting sort, tie-by-predecessor-rescan: **4.47 ms** (hist 0.62 / scan 0.93 /
  place 2.94).
- 3-pass counting sort, tie-by-warp-match (shipped): **2.14 ms** ≈ 141 GB/s effective
  (128 MB codes read twice + 16 MB table ×3 ≈ 304 MB moved) — **2.09x** over the rescan
  tie, 576x over the self-contained design.
- **Checklist**: coalescing ✓ (one row of 8 consecutive words per thread); warp shuffles ✓
  (`__match_any_sync` tie grouping); vectorized I/O — evaluated: rows are 8-word (32 B)
  so a thread's row load could be one 32-byte vector, but the access pattern is already
  fully coalesced across the block and 141 GB/s effective leaves ~90 GB/s to the measured
  DRAM peak mostly in the hist/scan table traffic; not worth a specialized path. smem
  atomics ✓ (hist kernel, 256-way contention on 257 bins — measured exact).

## Teaching pass
- Top-k with a total order (score = dist*N + index) is a **counting sort**, not a
  selection problem: keys in a tiny dense range [0,256] make histogram + prefix-sum +
  placement O(N) with zero comparison-network risk. The bitonic alternative's
  chunk-merge bookkeeping was both slower to get right and the source of the only
  unsolved bug of the session.
- The tie rule (ascending index) is what makes stable placement natural: process codes
  in index order within each block, and a per-block base + intra-block rank reproduces
  global (distance, index) order exactly.
- `__match_any_sync` is the right tool for "count my equals among my warp peers" — one
  instruction replaces the 128-row rescan that dominated the runtime. Remember the two
  hybrid rules: leader-writes-smem for the per-group aggregate, `lanemask_lt` popcount
  for intra-group rank; and zero any smem region that dead warps won't write.
- Debugging discipline: the single most expensive wrong turn of this session was
  attributing a reproducible failure to a hardware memory anomaly while editing a file
  the build never compiled. When an "impossible" bug survives every fix, re-verify the
  pipeline — which source file, which arch, which binary — before theorizing.

## Efficiency sweep round 7 (2026-12-05)

Shipped solve() probed directly: baseline **3.4650 ms** (the bench.cu's
own variant copies measure 1.981 for a different pipeline — the shipped
solve() includes 2 per-call `cudaMalloc`/`cudaFree` pairs of 16 MB
per-block-histogram buffers). Fixed with the cached-workspace pattern
(static pair grown on demand). Re-probe: **1.9816 ms (1.75x)** — the
cudaMalloc/Free of large buffers synchronizes and dominated. CUDA
harness bar PASS.

## Round-26 (2026-12-12, two-level scan: 1.942 -> 1.472 ms, -24.2%)

**Phase attribution found the lever.** The bench splits the three passes:
`hist 0.598 | scan 0.911 | place 0.527` of a 2.037 ms total. The scan is
**44.7% of wall** and runs as `scan_kernel<<<1, 257>>>` — ONE block on a
48-SM part.

**Why one block is the problem.** Each of the 257 threads walks
`num_blocks` = 15625 DEPENDENT loads. The scan moves 32.1 MB (16 read + 16
write) in 1.0 ms = **32 GB/s = 13% of the ~250 GB/s wall**. That is the
latency-bound signature, not a bandwidth bound: the chain is 15625 long and
nothing else is in flight.

**The fix: split the BLOCK axis into SEG segments.** Each bin's walk becomes
`num_blocks/SEG` long and `SEG * ceil(NBINS/8)` blocks run instead of one.
Five kernels replace the single-block fold:

| kernel | does | chain length |
|---|---|---|
| `htk_segTot_kernel` | within-segment running sum + segment totals | nb/SEG |
| `htk_binGrand_kernel` | per-bin grand total over segments | SEG |
| `htk_bucketPrefix_kernel` | the NBINS-wide prefix over bins (1 block, 257 adds) | 257 |
| `htk_segBase_kernel` | `bucket_start[b] + sum_{seg'<seg}` | SEG |
| `htk_emit_kernel` | `place_start = seg_local + seg_base` | nb/SEG |

Traffic rises from 32 MB to ~96 MB and it **still wins by 43%** on the scan
phase, because the single-level form was nowhere near the bandwidth bound.
`SEG=8` measured best (-43.1%); 4/16/32 gave -40.1%/-43.2%/-39.8%, so the
choice is not sharp.

**Measured on `solve()` directly** (best-of, 3 runs each):

| | ms |
|---|---|
| single-block scan | 1.9377 / 1.9460 / 1.9417 |
| two-level scan | 1.4871 / 1.4756 / 1.4535 |

**-24.2%** on the mean. The bench's own variant line still reads 1.95 ms
because it times `scan_kernel_benchv`, a frozen copy of the OLD design — the
same trap as round-24 p09 on grouped-gemm. `bench.cu` now prints a
`solve() (shipped path)` line alongside it (1.501 ms).

**Correctness.** Bit-identical to the single-block scan on the N=4M table
(0 mismatches over 4.0M entries), and an exact match against a CPU
`partial_sort` reference on 30 cases: N in {1,2,3,255,256,257,1000,4096,
65536,1000000} x 3 distance distributions (uniform random, all-ones/all-zeros
extremes, and all-distances-zero). The degenerate case matters because it
exercises `seg_len` clamping at small `num_blocks`.

**The bug this cost, recorded because it is a class.** The first version
guarded the segment-total store with `if (threadIdx.x == 0)`, copied from the
single-block kernel where thread index IS the bin. Here `threadIdx.x` indexes
a bin *within a block of HTK_BPB=8*, so the guard silently dropped bins
1..7 of every block — 3,998,046 mismatches, first at `c=0 b=2`, with the
diff a clean constant offset. **A guard that was correct at BPB=1 is wrong at
BPB=8.** Each thread owns a distinct bin, so no guard is needed.

Harness PASS (cuda leg). Phase-2 legs fail on the unmodified baseline
identically (`/tmp/p2env` absent after the Dec 10 outage) — pre-existing.
