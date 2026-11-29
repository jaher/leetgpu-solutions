# Non-Maximum Suppression — transcript

## Goal
Greedy NMS: order boxes by (score desc, index asc); each unsuppressed box is kept and
suppresses every later box with IoU strictly > threshold. keep[] indexed by ORIGINAL
order, every entry written, un-initialized buffer. Perf shape N=16384.

## Design (shipped)
Three stages:

1. **Bitonic sort** of packed (score-bits, 0xFFFFFFFF − idx) 64-bit keys — score
   descending, index ascending on ties; N padded to 32,768 with key 0 (score bits 0 =
   +0.0, sorts after every real score including exact 0.0 ties, because the packed
   low word still orders real indices first). The bitonic network runs as 15 kernel
   launches (one round each, grid-stride over global memory) — launch overhead is
   microseconds against the sweep.
2. **Suppression sweep** — ONE block of 1024 threads walking the sorted order
   serially (the chain is inherently serial: a suppressed box never suppresses).
   Suppressed flags live in a **smem bitmask** (2.5 KB): per-iteration flag reads and
   sweep writes are smem ops; one `__syncthreads` at each loop end keeps the mask
   coherent. Each keeper's sweep assigns candidates to threads (coalesced IoU tests
   against the keeper's box, coordinates read from L2-resident global).
3. **keep[]** — written by the sweep itself (1 for keepers), pre-zeroed via memset
   (every entry written).

## Development (failures and fixes)
- **Padding key direction.** The first cut padded with score = −1.0f whose IEEE bit
  pattern (0xBF800000) as an unsigned integer is LARGER than every non-negative
  score's bits — padding sorted FIRST and poisoned the sweep. Fixed with key 0: real
  0.0-score boxes still sort ahead of padding on the packed low word (their indices
  are smaller). The tie-order packing (index ascending) is verified by the
  equal-scores spec case.
- **Sync-count reduction (measured):** two `__syncthreads` per sweep iteration
  (flag-coherence + sweep-coherence) measured 67 ms; collapsing to the single
  loop-end sync with the smem bitmask: **54.1 ms** (1.24×).
- **Smem order prefetch (rejected by measurement):** decoding the sorted indices into
  80 KB of dynamic smem made the kernel SLOWER (99 ms — smem bank conflicts on the
  scattered index reads beat L2's latency hiding). Reverted; the packed-key decode
  from global (L2-resident pairs) stays.

## Verification
- `./harness/test.sh non-max-suppression` → **PASS**: statement example (hand-checked
  keep = [1,0,1,0,1,0]), single box, identical boxes, equal scores (index-order tie),
  threshold 0 (any overlap suppresses), threshold 1 (nothing suppresses — IoU is
  strictly less than 1 for distinct boxes), 2000-box random clusters, N=5000
  (padding boundary), perf shape — against a CPU std::stable_sort + greedy reference,
  exact int comparison.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral sort + sweep).

## Benchmarks (GB10, 2026-11-29, N=16384, best of 5)
- 2 syncs/iteration global-flag version: 66.9 ms
- smem bitmask, 1 sync/iteration (shipped): **54.1 ms** (kept 7131 of 16384)
- smem order prefetch: 99.0 ms — rejected.
- The floor is the serial chain: 16,384 iterations × 1 sync ≈ 24 ms of barrier time
  alone; the sweeps add ~1.7 ms of IOU work per thread. A GPU-friendly exact NMS
  would need a different formulation (e.g., interval trees or approximate clustering);
  the greedy chain is what the challenge specifies.
- **Checklist**: bitonic sort ✓ (15 grid-stride rounds); smem bitmask ✓; packed-key
  tie ordering ✓; vectorized I/O — NA (4-float box reads, already L2-resident);
  tensor cores — NA (integer/comparison work).

## Teaching pass
- Packing a composite sort key into one integer (score bits high, inverted index low)
  makes a comparator-less bitonic sort express tie rules for free — but IEEE bit
  patterns only order monotonically for NON-NEGATIVE floats; −1.0f sorts above +1.0f
  as unsigned. Padding keys must be chosen in the packed domain, not the value domain.
- Serial-chain algorithms on GPU: minimize barrier COUNT, not barrier cost. The
  bitmask moved flag traffic to smem AND halved the syncs; the 80 KB prefetch looked
  like a win and measured 2x worse — smem over-subscription (82 KB/block kills
  occupancy and adds bank conflicts) beats a 200 ns L2 read.
- NMS's exact greedy chain is O(N) sequential steps; the GPU win is parallelizing
  each step's O(N) suppression sweep, not the chain itself.
