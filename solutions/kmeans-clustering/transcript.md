# kmeans-clustering — transcript

## Goal

LeetGPU #20 (hard). Lloyd's k-means on 2D points: assign each point to the
nearest centroid (squared Euclidean, ties to the lowest index), recompute
centroids as means of assigned points, `max_iterations` rounds (or until
convergence), write labels (int32) + final centroids (fp32). k ≤ 1000,
n ≤ 1M. Perf shape k=5, max_iter=30, n=10,000.

## Design

Two kernels per iteration, one iteration counter on the host:

1. **`km_assign_kernel`** — thread per point, scalar loop over all k
   centroids (2 loads each), strict `<` argmin so distance ties resolve to
   the lowest index; an atomicAdd counter tracks label changes.
2. **`km_update_kernel`** — block per centroid; the block scans ALL n points
   summing x/y (fp64 accumulators) of its members plus a count via shuffle
   reduction; thread 0 divides (empty cluster → keep previous centroid).

The host loop runs assign → update → reads the change counter → breaks when
zero. Fixed points are stable under assign∘update, so early exit equals
running all max_iterations.

fp64 in the update matters at n=1M: summing 1M fp32 values in fp32 loses
~3-4 digits of the mean; the reference-class implementations (and the
statement's 1e-2 tolerance vs 1e6-magnitude sums) effectively require it.

## Development with failures

1. **Convergence-check placement changed the semantics.** The kernel ran
   assign → update → read-change → break; the first CPU reference broke
   BEFORE the update on the no-change iteration, so for k=1 (labels never
   change, one iteration suffices) the reference returned the INITIAL
   centroid while the kernel returned the MEAN — a 0.14 discrepancy on
   nd(0,1) data. The correct semantics: **on a converged iteration the
   centroids still update** — the final centroids must be the means of the
   final labels. Reference fixed to assign → update → break. This is a
   specification-reading bug, not a kernel bug: the statement's "assign ...
   and update ... iteratively" puts update inside every iteration including
   the last.
2. **k=1 sanity case earned its place**: it's the only input where the
   convergence path (no label ever changes) is exercised, and the only one
   that catches update-on-last-iteration bugs.

## Verification

- `harness/specs/kmeans-clustering.cu`: statement example, k=n, k=1,
  duplicate points (exact distance ties → lowest-index rule), far-initialized
  centroid (empty-cluster path), single iteration, 3-clusters-with-k=5
  (merge/empty dynamics), moderate (20k×8×30), perf shape (10k×5×30) — all
  PASS. Labels compared EXACTLY (integer semantics); centroids at 1e-2 +
  1e-2·mag. The CPU reference mirrors the kernel's tie rule, fp64 means,
  empty-cluster rule, and update-on-converged-iteration order.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu`, best of 5 (30 iterations, early convergence typically ~8-12):

| case | time |
|---|---|
| perf shape n=10,000, k=5 | **1.033 ms** |
| stress n=1,000,000, k=5 | **45.65 ms** |

The perf shape is launch-bound again (~20 iterations × 4 launches ≈ 1 ms).
The 1M-point stress streams 8 MB/iteration through the assign kernel and
runs 5 update blocks each scanning 1M labels — ~45 ms for ~20 effective
iterations ≈ 2.3 ms/iteration ≈ 7 GB/s of label traffic (the update pass
re-reads labels k times; a grouped-scan variant would cut that, documented
as next step but unnecessary at the statement's perf shape).

## Teaching pass

- **Convergence checks have a semantic side: WHERE you stop decides WHAT
  the final state is.** k-means is a fixed-point iteration, so the labels
  are identical either way — but the centroids differ by exactly one update.
  Any algorithm whose output includes derived state (centroids = f(labels))
  must define whether the last derivation runs. Read the statement's loop
  phrasing as an order of operations, not a summary.
- **Ties and empties are the two unspecified corners of k-means; both need
  a rule and a test.** Lowest-index tie-breaking (strict `<`) matches the
  canonical implementations; empty clusters keeping their previous centroid
  is the standard guard against centroid collapse. The far-centroid case
  exercises the latter deterministically.
- **fp64 accumulators are cheap insurance in reduction-heavy iterations.**
  The update pass sums up to n values per centroid; at n=1M the fp32 error
  bound (~0.03% of the sum) starts to matter against a 1e-2 tolerance on
  small-magnitude means. The cost (one double per thread-lane) is nothing.
- **Early exit on a change counter is free convergence detection** — one
  atomicAdd per changed label, one 4-byte readback per iteration; the
  readback's implicit sync also bounds the pipeline per iteration.

## Efficiency sweep round 8 (2026-12-05)

Baseline re-measure: **1.0488 ms** (bench.cu perf shape n=10000, k=5).
Pathology: three per-call `cudaMalloc`/`cudaFree` pairs (cx, cy, changed
flag). Fixed with cached static buffers grown on demand; the D2D centroid
copies stay (per-call input data). Re-bench: **1.0377 ms (-1.1%)**; the
stress shape (n=1M) unchanged at 45.8 ms (iteration-bound, not alloc-
bound). CUDA harness bar PASS.
