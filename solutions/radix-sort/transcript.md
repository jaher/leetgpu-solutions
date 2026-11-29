# radix-sort — transcript

## Goal

LeetGPU #36 (hard). Sort N ≤ 100M unsigned 32-bit keys ascending (bare keys,
no payload); the statement mandates the radix algorithm. Perf shape
N = 50M — 200 MB in, 200 MB out, 4 LSD passes over 8-bit digits.

## Design

Four 8-bit digit passes (shifts 0/8/16/24), each pass = three kernels with
ping-pong buffers:

1. `rs_hist_kernel` — one 1024-thread block per 1024-key chunk; block-local
   256-bin smem histogram (atomicAdd), written to `hist[b*256 + digit]`.
2. `rs_scan_kernel` (single block) — thread-per-digit column sums produce
   (a) `rank[b*256 + d]` = count of digit-d keys in all chunks BEFORE b, and
   (b) `base[d]` = total count of all digits < d (thread-0 scan over 256
   column totals).
3. `rs_scatter_kernel` — one 1024-thread block per chunk, one key per thread.
   Position = `base[d] + rank[b*256+d] + warp_prefix + intra_warp` where the
   last two come from `__match_any_sync` same-digit ranking
   (`popc(m & lanemask_lt)`) plus leader-written per-warp counts
   (`s_warp[32][256]`, zero-initialized) folded with a warp-order prefix.

The stability machinery (match-any + warp prefix + block prefix) is the
whole design: see failures for why atomic tickets are disqualified.

## Development with failures

Four bugs, in discovery order — this problem fought back:

1. **Atomic ticket scatter is UNSTABLE (the fundamental one).** The first
   draft scattered via `base[d] + atomicAdd(&cnt[d], 1)` on the grounds that
   "bare keys need no stability". WRONG: stability is required per PASS, not
   per key. Elements sharing the current digit but differing in lower bytes
   must keep their relative order — after pass 2 the array is ordered by
   (b2,b1,b0), and pass 3's tickets reorder same-b3 elements arbitrarily,
   destroying the lower-byte order. Failure signature: output is a
   permutation of the input (multiset exact) with values swapped WITHIN
   digit groups — and a top-byte-only sanity check reports "0 violations"
   because every element of the scrambled group shares the top byte. The
   fix is the full stable-ranking scheme above. **"Order doesn't matter" is
   true only for equal FULL keys; every radix pass must be stable in the
   current digit.**
2. **Grid/geometry mismatch between scatter blocks and rank rows.** With
   4096-key chunks but 256-thread scatter blocks, `gidx/RS_CHUNK` mapped 16
   scatter blocks onto ONE rank row — all blocks wrote the same positions,
   clobbering each other (the n=256 case passed because there was exactly
   one scatter block; n=512 was the first failure). Fixed by unifying the
   geometry: hist chunk = scatter block = 1024 threads/keys, so
   `rank[b*256+d]` is exactly block b's prefix. **Rank granularity, hist
   chunking, and scatter blocking must be the same decomposition — three
   views of one grid.**
3. **s_warp never zero-initialized** — atomicAdd onto garbage smem inflated
   warp counts randomly. Fixed with a zeroing loop + syncthreads.
4. **base[] double-counted** — the scan folded `base[d]` into `rank[...]`
   while the scatter added `base[d]` again; every position doubled. Fixed:
   rank rows hold chunk-prefixes only; base is added once in the scatter.

The debugging chain is worth recording: isolated kernels all passed
(hist ✓, scan ✓, scatter ✓ on a 64-key toy) while the composition failed —
the bugs lived in the INTERACTIONS (stability across passes, geometry
across kernels, initialization across launches), exactly where unit tests
don't look.

## Verification

- `harness/specs/radix-sort.cu`: both statement examples, extremes
  (0/UINT32_MAX/duplicates), N=1, chunk boundary (4097), random 100k,
  duplicate-heavy 100k (atomic-free path stress), and the perf shape N=50M
  against a full std::sort reference — all PASS with exact integer
  equality.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N = 50M, best of 3:

| variant | time | throughput |
|---|---|---|
| 4 passes × (hist + scan + stable scatter) | **41.81 ms** | ~77 GB/s effective (3.2 GB moved) |

Each pass streams 400 MB of keys (read + write) plus ~50 MB of
hist/rank traffic; the stable scatter's smem fold adds negligible time.
77 GB/s against the 232 GB/dram-stream peak reflects the scattered write
pattern (each thread writes to a data-dependent position — poor coalescing
is inherent to key-scatter radix; cub gets around it with digit-major
reordering inside smem, a documented next step). 41.8 ms for 50M keys is
~838 Mkeys/s, inside the family range for a from-scratch radix.

## Teaching pass

- **Radix sort = stability + prefix sums. Every other detail is plumbing.**
  The three real bugs (unstable tickets, geometry mismatch, uninitialized
  smem) all broke one of the two invariants: per-pass stability and exact
  prefix composition. When a sort fails, check whether the output is a
  permutation (it was) and whether order breaks within equal-digit groups
  (it did) before touching the kernels.
- **A "0 violations" check can be blind.** The pass-3 digit-order check
  passed while the array was scrambled because all compared values shared
  the top byte. Verify sorts against a full reference (std::sort), not
  against a weaker property of themselves — property checks inherit the
  blind spots of the property.
- **Geometry consistency across kernels in a pipeline:** the histogram
  chunk size, the rank matrix row width, and the scatter block size are
  three spellings of the same number. Derive them all from ONE constant
  (RS_CHUNK) and assert the launch math — the n=256-passes/n=512-fails
  signature is the tell.
- **smem counters need explicit zeroing every launch** — no exception.
  atomicAdd on uninitialized smem is the distributed analogue of reading an
  uninitialized accumulator; it passes small tests (garbage happens to be
  small) and explodes at scale.
