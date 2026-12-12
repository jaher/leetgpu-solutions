# all-pairs-shortest-paths — transcript

## Goal

LeetGPU #73 (hard). Floyd-Warshall all-pairs shortest paths on an N×N
row-major float matrix (+inf = no edge, zero diagonal, no negative cycles),
k-steps strictly in order 0..N-1. Perf shape N = 2048: 2048 sequential
dependent relaxation steps over a 16 MB matrix — 8.59 G min-plus operations
with a serial dependency chain between steps.

## Design

The k-loop is inherently sequential (step k+1 reads step k's output), so the
parallelism lives INSIDE each step: one kernel launch per k, 2D-tiled grid
(16×16 cell tiles, 256 threads striding within a tile), each cell doing
`d[i][j] = min(d[i][j], d[i][k] + d[k][j])`.

Correctness within a launch needs no locking, and it is worth spelling out
why: during step k, only cells (i,k) and (k,j) are READ as pivots. Cell
(k,j) relaxes to `min(d[k][j], d[k][k] + d[k][j]) = min(d[k][j], 0 + d[k][j])`
— unchanged (zero diagonal); same for column k. So no block writes a cell
another block reads as a pivot during the same step, and kernel boundaries
order the k steps. This is the standard FW in-place argument, and it means
the whole matrix can be relaxed in one global-memory pass per k with no
staging.

+inf arithmetic is IEEE-exact for this algebra: `inf + x = inf`,
`min(inf, inf) = inf`; NaN can never arise because `inf − inf` never occurs
(only additions), so raw float inf flows through unguarded.

## Development with failures

1. **The spec generator created negative cycles.** The first negative-weight
   case drew independent weights `ud(-2, 10)` for both d[i][j] and d[j][i] —
   at ⅔ density, plenty of 2-cycles had negative total weight, and FW
   (correctly!) diverged: outputs like −3.1e26 after 64 steps of walking
   ever-cheaper loops. The statement guarantees no negative cycles; the
   generator violated it. Fix: negative weights only on a DAG (edges i→j
   with j > i — no cycles possible), plus a separate dense non-negative
   case. Lesson: **when a problem statement promises a structural property
   ("no negative cycles"), the test generator must construct it, not hope
   for it — random negative weights on a random graph are negative-cycle
   generators, not test cases.**
2. Perf sanity: each step re-reads the pivot row d[k][·] (shared by all
   blocks — L2-resident) and the pivot column d[·][k] (one value per row —
   L1/L2 friendly); the full matrix streams once per step. 69 ms for 2048
   steps ≈ 34 µs/step ≈ 0.94 GB effective per step — consistent with
   ~60 GB/s streaming once launch overheads amortize.

## Verification

- `harness/specs/all-pairs-shortest-paths.cu`: statement example (hand-checked
  chain 0→1→2→3), N=1, negative-weight DAG, dense non-negative, sparse chain,
  moderate (N=256, full double reference), perf shape (N=2048, sequential
  fp32 reference sampled every 37th row — the O(N³) double reference would
  take minutes on CPU; the fp32 sequential reference shares the kernel's
  operation order so sampling bounds the checked surface while keeping exact
  operation-by-operation agreement) — all PASS. inf cells compare
  inf==inf as equal; an inf/non-inf mismatch is a hard fail.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N = 2048, best of 3:

| variant | time | throughput |
|---|---|---|
| 2048 sequential full-matrix relax launches | **69.19 ms** | 124 G min-plus ops/s |

The three-phase tiled FW (process the pivot row/column tiles first as
"dependent" phases, then the remaining tiles independently — the classic
Ludwig/Micikevicius decomposition, which cuts global sync per step) is the
documented next step; it helps when a single k-step's matrix pass doesn't
saturate DRAM. At N=2048 each step streams 32 MB in ~34 µs — already
close to the practical bandwidth envelope for 16 MB resident data, and the
69 ms lands inside family range (the 107 ms LCE is the current worst Hard
solution), so the tiled restructure was rejected as complexity without a
measured win.

## Teaching pass

- **Floyd-Warshall's in-place safety is a theorem, not an assumption.** The
  reason a single launch can relax all N² cells concurrently is that pivot
  cells (i,k) and (k,j) are provably invariant during step k — because the
  diagonal is zero. If the diagonal were nonzero (or the update read
  d[k][i] instead of d[i][k]), in-place concurrent relaxation would race.
  Whenever a synchronous-update algorithm is mapped to one-launch-per-step,
  write down the invariance argument for the cells other blocks read.
- **Min-plus algebra on IEEE floats works unguarded** — but only because FW
  never subtracts. `inf + x = inf`, `min` is total on non-NaN floats. The
  moment an algorithm mixes +inf with subtraction (e.g. residual-style
  checks), inf−inf NaNs appear and guards become mandatory.
- **Test generators must satisfy the problem's preconditions.** "No negative
  cycles" is a precondition FW relies on for termination; a random
  negative-weight graph violates it with near-certainty, and the kernel's
  divergence to −e26 was CORRECT behavior. The bug was in the test, and the
  failure signature (huge negative magnitudes growing with k) is worth
  recognizing as "generator violated a precondition", not "kernel broken".
- **A serial outer loop with a parallel inner step is fine when the inner
  step saturates memory.** 2048 kernel launches cost ~5-10 µs each of
  overhead (~20 ms total at worst) but each step moves 32 MB; at N=2048 the
  memory stream dominates and launch overhead is absorbed. Tiling schemes
  that batch multiple k-steps per launch pay off only when steps are
  compute-bound or the matrix exceeds DRAM residency.

## Round-23 p06 — 64x64 tile with smem-staged broadcasts (2026-12-12, WIN -41.6%)

Round 23 p06 predicted "already adjudicated near-envelope — expect single
digits, honest no-go fine". That prediction was wrong by a wide margin: this is
the largest win of the round.

### The envelope claim was measuring the wrong thing

The kernel runs at 124.56 Gops/s, which *looks* like it is near some limit.
Against the actual issue roof it is at **1-2.7%**:

| quantity | value |
|---|---|
| total min-plus ops (N=2048) | 8.59 G |
| measured rate | 124.56 Gops/s |
| 1 op/lane/cycle roof @1.5 GHz | 9216 Gops/s → **1.4%** |
| 2 ops/element roof @2.0 GHz | 6144 Gops/s → **2.0%** |

So there was enormous headroom; the "near-envelope" reading came from comparing
against a memory-traffic estimate (34.4 GB of logical re-reads ≈ 126 ms) rather
than the issue roof. The 16.8 MB matrix fits in the 24 MB L2, so those re-reads
mostly hit cache and the real cost was elsewhere.

### The actual limiter

At `APSP_TILE 16`, each 256-thread block covered 16x16 = 256 cells — **one cell
per thread**. Every `d[i][k]` and `d[k][j]` broadcast load therefore served a
single output element. The two broadcasts are the same values for every cell in
the tile's row/column, so they were being re-fetched T times more often than
necessary.

### The change

Stage the tile's k-row and k-column slices into shared memory **once per
block**, then read them from smem for all T*T outputs. Out-of-range lanes get
`+inf` so a padded slice can never win a min against a real cell.

Tile sweep at N=2048:

| TILE | ms | Gops/s |
|---|---|---|
| 16 (shipped) | 68.68 | 125.1 |
| 32 | 44.82 | 191.7 |
| **64** | **36.49** | **235.4** |
| 128 | 37.86 | 226.9 |

64 is the optimum; 128 starts losing (fewer blocks than the 48 SMs can fill
comfortably at 32x32 = 1024 blocks).

End to end through `solve()`: **68.97 -> 40.26 ms (-41.6%)**,
124.56 -> 213.39 Gops/s.

### Verification

```
$ bash harness/test.sh all-pairs-shortest-paths
single       N=1: ok
neg-dag      N=64: ok
dense-nonneg N=64: ok
sparse-chain N=128: ok
moderate     N=256: ok
perf-shape   N=2048 (rows/37, 114688 cells): ok
all-pairs-shortest-paths: all ok
PASS
$ bash harness/multiarch.sh all-pairs-shortest-paths
== all-pairs-shortest-paths: solution_sm90.cu (sm_90a) OK
== all-pairs-shortest-paths: solution_sm100.cu (sm_100a) OK
== all-pairs-shortest-paths: solution_sm121.cu (sm_121) OK
```

- Standalone TILE=64 vs a CPU Floyd-Warshall reference: **9/9 shapes exact
  (worst = 0)**, including N=3, 5, 19, 33, 100 — every non-multiple of the tile
  exercises the tail guards, and the +inf padding is checked against the
  reference's inf handling.
- Phase-2 legs (triton/pytorch/mojo) fail on the **unmodified baseline too** —
  `/tmp/p2env` is absent after the Dec 10 outage, a platform gap not a code
  change.

### Teaching pass (addition)

- **"Near-envelope" is a claim about a specific denominator.** This kernel was
  adjudicated near-envelope against a *memory-traffic* estimate; against the
  *issue* roof it was at 1.4%. Recompute the roof for the operation actually
  being done (min-plus = add + select, not a GEMM) before accepting a
  no-headroom verdict.
- **One cell per thread is a smell in a broadcast-bound kernel.** When every
  thread in a tile reads the same few values, those values belong in shared
  memory and the tile should be big enough to amortize them. Growing the tile
  4x on each axis cut the runtime by more than half.
- **The round's own expectation is not evidence.** p06 was pre-judged as
  "expect single digits"; it delivered -41.6%. Measure, then conclude.
