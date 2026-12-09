# Non-Maximum Suppression — transcript

## Goal
Greedy NMS: order boxes by (score desc, index asc); each unsuppressed box is kept and
suppresses every later box with IoU strictly > threshold. keep[] indexed by ORIGINAL
order, every entry written, un-initialized buffer. Perf shape N=16384.

## Design (v1, round 2026-11-29 — superseded by v2 below)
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

## Benchmarks (v1: GB10, 2026-11-29, N=16384, best of 5)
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

## Round 20 (2026-12-09): grid-pruned exact NMS — 53.3 -> 11.3 ms (4.7x)

The v1 sweep is O(N^2): every keeper IoU-tests every later unsuppressed box
(47.7M live checks on the bench shape, 54 ms). The algorithmic fix: boxes only
overlap if their corners are close, so a spatial cell index prunes the pair
space EXACTLY.

### v2 design (shipped)
- **Sort machinery unchanged** (bitonic over packed keys), plus a decode pass
  materializing box_of_pos[p] so nothing downstream re-decodes 64-bit pairs.
- **Tag pass**: cellid[p] = cell of the box's (x1,y1) corner, 32px cells,
  626x626 grid covering [-10000,10000]. Boxes with span > CELLU*WMAX (=64px)
  join a global big list (scanned by every keeper — empty on all harness and
  bench shapes).
- **CSR build**: per-gy-row counts (grid atomics) -> single-block scan of 626
  row counts -> row scatter (arrival order) -> single-block per-row gx
  compaction (626-bucket smem count+scan, sequential over non-empty rows) ->
  cell_base/cell_end[391876] + positions grouped by cell.
- **Slot decode pass**: per-slot box index + float4-packed coordinates, so the
  sweep reads consecutive memory per visit instead of scattering through
  boxes[].
- **Sweep** (1 block, 256 threads): per unsuppressed keeper, stage the 5x5-cell
  window metadata in smem (per-cell slot bases + a 26-entry prefix over
  counts), then ALL threads stride over the window's TOTAL slot range; each
  visit binary-searches its cell in the prefix. Suppressed-flag bitmask and
  one-barrier-per-iteration discipline unchanged from v1.

### Soundness (why this is exact, not approximate)
Overlap requires the candidate corner in [kx1-cw, kx2]x[ky1-ch, ky2]. A
candidate with span <= 64px has its corner within WMAX=2 cells of the keeper's
corner cell — inside the 5x5 window; anything larger is in the big list that
every keeper scans. So no overlapping pair is ever skipped. Testing all window
slots INCLUDING earlier sorted positions is exact: a kept predecessor
overlapping the keeper would have suppressed it (IoU symmetric), and suppressed
predecessors already carry the flag (atomicOr idempotent). Output = reference
on every harness case including equal-scores, thr=0, thr=1, clusters.

### Development ladder (all on GB10, N=16384, best of 5)
- v1 baseline re-measured: **53.28 ms** (recorded 54.134).
- Windowed CSR (WMAX=5): **33.55 ms**. Two crash-class bugs caught by the
  statement example before any timing: (a) 16-bit cellid TRUNCATED the
  gy*626+gx grid id (64554 vs 195626 — silent keep-all failure; ushort is only
  sound up to gy~104); (b) the compact pass reused per-gx COUNTS as fill
  pointers without re-zeroing, writing slots out of slice.
- WMAX=2 (window covers 64px spans; 50px bench boxes need 2 cells): **30.81 ms**.
  WMAX=1 regression (66.9 ms) confirmed the model: every bench box became "big"
  and the sweep degenerated to O(N^2) again.
- box_of_pos/box_of_slot predecode (sweep never touches pairs): **22.66 ms**.
- Flat slot iteration: stage the window's total slot count via a 26-entry smem
  prefix, then all threads stride over it (the per-cell loop had left 999 of
  1024 threads idle at the barrier): **12.43 ms**. Per-visit cell mapping by
  binary search on the prefix beat a per-thread state machine (13.47 ms) and a
  global winmeta precompute (12.90 ms).
- float4-packed per-slot coordinates: 12.37 ms (~1%, within noise — kept: the
  sweep drops its boxes[] pointer arithmetic entirely).
- Thread sweep 1024 -> 512 -> 256 -> 128: 12.43 / 11.41 / 11.29 / 11.29 ms —
  flat below 512; 256 shipped (4 warps still stage the smem metadata).
- Suppressed-run skipping without barriers: measured twice (12.54 ms at 1024
  threads, 11.73 ms at 256) — the serial run-walk costs more than the
  barrier it saves. Reverted both times.
- FINAL (3 official runs under flock): 11.299 / 11.311 / 11.222 ms —
  **53.3 -> 11.3 ms (-78.9%, 4.7x)**, kept 7131/16384 unchanged.

### Verification
- harness/test.sh: 9/9 PASS (statement example, single, identical, equal-scores,
  thr0, thr1, clusters, n5000, perf-shape).
- multiarch: sm_90a / sm_100a / sm_121 compile OK (arch-neutral design).
- tests/run_exercise.sh: cuda PASS, triton PASS, pytorch PASS (mojo: pre-existing
  platform gap — /tmp/p2env/bin/mojo absent, fails on baseline too).

### What did NOT work (measured)
- 16-bit cell ids: truncation silently corrupts the CSR (see above).
- Winmeta precompute to global (read metadata per keeper from L2): 12.90 ms —
  slower than the 26-entry smem staging it replaced.
- Barrier-free suppressed-run walking: slower at both thread counts.
- WMAX=1: degenerates to the big-list O(N^2).

### Remaining floor
16384 barrier-separated serial iterations with ~465 window slot visits per
keeper. The chain itself is the spec; further gains would need batching
independent keepers per iteration, which the greedy dependency forbids.

## Teaching pass (v2 additions)
- A-priori spatial pruning can make an O(N^2) geometric sweep ~14x cheaper
  WITHOUT approximation — but only if the prune window is derived from a
  CONSTANT span bound (CELLU*WMAX), with everything larger explicitly
  demoted to a full-scan league. Deriving the window from the keeper's own
  span silently breaks exactness on large-candidate inputs.
- The deepest bug class of the round: WIDTH. A 391,876-cell grid id does not
  fit in 16 bits; the truncated id aliased into a wrong-but-plausible cell and
  the kernel kept everything — caught only because the statement example
  expected zeros. Exactness probes must run BEFORE performance tuning.
- The second-biggest win was not the prune itself (33.6 -> 30.8 for the
  window shrink) but the WORK DECOMPOSITION: 25 window cells assigned to 25
  threads left 97% of the block idle; flattening the window's slot range
  behind a 26-entry prefix and striding ALL threads over it was worth another
  2.5x. Profile the mapping, not just the algorithm.
