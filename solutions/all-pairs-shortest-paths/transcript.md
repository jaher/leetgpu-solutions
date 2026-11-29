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
