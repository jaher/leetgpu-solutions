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

## Round 20 — grouped LSD radix (2026-12-09)

The v1 scatter wrote each key to a fully random global position: measured
in isolation, random 4B writes run at ~20 GB/s on the GB10 while the
coalesced copy runs at 245 GB/s — the write pattern, not the ranking
math, owned the 41.6 ms. The run-length sweep pinned the design space:
write-only throughput at 32/64/128-element contiguous runs (random
starts) = 144/259/253 GB/s; both-sides-coalesced tile permutation =
223 GB/s. The win is in assembling long contiguous digit runs, i.e. the
cub digit-major smem reorder the v1 transcript flagged as the next step.

**Design (shipped):** window granularity 16384 keys (8× v1's blocks).
Per-warp runs of 512 keys load warp-contiguously (coalesced). Stability
ranks come from packed u16-pair per-(warp, digit) counters — one u32
atomicAdd per element, half selected by digit parity (naive u16 rows
misalign u32 atomics); the counter is cumulative across load
iterations, so the returned value IS the index-order rank within the
warp's whole run. A segment-layout prefix (s_seg[w][d], warp-major
d-minor, built by warp shuffle-scans of row totals) places
same-(warp,digit) keys CONTIGUOUSLY in smem. Phase 6 then assembles
each digit's ~64-element window run from the 32 per-warp segments in
warp order (lane = segment owner, shuffle-scan = segment start within
the run) and writes it as ONE contiguous global run at
base[d] + rankw[window][d]. rankw is read cooperatively (32-lane
coalesced load + shuffle-broadcast) instead of 8 scattered reads.
The global scan over the (window, digit) matrix is hierarchical (4
segment slots × 32 rounds, running smem fold) — 0.137 ms at the perf
shape vs 3.2–4.2 ms for v1's single-thread column scan.

**Ablation ladder (per-pass scatter, 50M keys, GB10):** streaming
floor through smem 1.62 ms; + ranking/hist machinery 1.68; v1-style
per-element global scatter 4.5; WIN=8192 grouped 3.99 → 3.35 (drop a
broken base-staging variant; XOR-swizzle no change — smem conflicts
were NOT the cost); WIN=16384 with packed counters **2.17 ms**.
The residual 0.5 ms over floor is the 64-long-run write pattern
itself (~148 GB/s write-side measured in isolation).

**Correctness hardening (before any timing):** the grouped ranking has
a subtle order-perversion trap — with the natural slot-major load
layout, per-(warp,digit) counters rank by SLOT-warp first, which is
NOT index order once elements wrap across load iterations (element
1024+ lands in warp 0's row again). Caught by a controlled identity
probe (keys 0..4095): expected lp(i) = 16·(i&255) + (i>>8), got
lp[256] = 4 ≠ 1. The fix is the warp-CONTIGUOUS load layout: warp w
owns keys [w·512, (w+1)·512) so (warp, iteration, lane) lexicographic
= index order and the cumulative counter rank is exactly index rank.
Second trap: staging base[] into smem produced garbage (s_base[0] read
13824 where 0 was written) and silently redirected every global write
— diagnosed by a write-counter probe (1024 of 4096 writes, output all
zeros) — keep base[] reads direct/global. Third: dynamic-smem size must
be passed at the LAUNCH (third config parameter), not just via
cudaFuncSetAttribute — SetAttribute alone "succeeds" while the launch
runs with 0 dynamic smem and the kernel writes out of bounds.

**Verification:** harness 9/9 PASS (statement examples, extremes,
single, chunk boundary, random 100k, duplicate-heavy, perf shape 50M
vs std::sort); multiarch sm_90a/sm_100a/sm_121 compile OK; triton and
pytorch legs PASS (mojo: pre-existing platform gap, /tmp/p2env/bin/mojo
absent).

**Benchmarks (GB10, sm_121, best of 5):**

| variant | time | throughput |
|---|---|---|
| v1: 4 passes × (hist + column scan + per-element scatter) | 41.63 ms | ~77 GB/s effective |
| grouped: hist + hier scan + WIN=16384 grouped scatter | **12.83 ms** | ~249 GB/s effective (3.2 GB moved) |

**41.63 → 12.83 ms (−69.2%, 3.25×)**, ~3.9 Gkeys/s. The effective
bandwidth now sits at the tile-permutation floor (~223 GB/s) — further
gains need either fewer passes (structurally opposed to run length:
11-bit digits shrink per-window digit runs to ~8 elements) or a
fundamentally different sort (sample sort / merge path), both out of
scope for this round.
