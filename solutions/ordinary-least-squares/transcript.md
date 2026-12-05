# ordinary-least-squares — transcript

## Goal

LeetGPU #33 (medium). Closed-form OLS: β = (XᵀX)⁻¹Xᵀy for X (n, F) full-rank,
n ≤ 100,000, F ≤ 1000, tolerance 1e-2 + 1e-2 relative (statement-mandated).
Perf shape is tiny (F=32, n=32) — the challenge is numerical robustness at
F=1000 where XᵀX is 1000×1000 and random-Gaussian conditioning reaches ~1e7.

## Design

Three stages, all fp64 until the final downcast:

1. **`ols_gram_kernel`** — block per feature i: b[i] = Σₖ X[k][i]·y[k] via
   shuffle reduction, and G[i][j] for j ≥ i via thread-strided dots over the
   n samples (fp64 accumulate), mirrored to the lower triangle. F=1000 gives
   1000 blocks; column-strided reads (stride F·4B) are the weak point but n
   is small enough that L2 absorbs it.
2. **`ols_cholesky_kernel`** — RIGHT-LOOKING column Cholesky in one block of
   1024 threads, L factorized in place into G (global memory): per column j,
   (a) diagonal `L[j][j] = sqrt(G[j][j])` (thread 0), (b) column
   `L[i][j] = G[i][j]/L[j][j]` (parallel), (c) rank-1 update of the trailing
   lower triangle `G[i][i'] −= L[i][j]·L[i'][j]` (parallel, triangular index
   map), all int… all fp64. Sequential depth F=1000, ~1.7e8 cell-updates
   total. Then forward/back triangular solves produce β.
3. **`ols_f32_kernel`** — device-side downcast of the fp64 β to the fp32
   output.

The right-looking formulation is chosen deliberately: per-column work after
the update step uses G *as-is* — no Σₖ<j re-subtraction — which halves the
arithmetic and, more importantly, removes a double-correction failure mode
(see failures).

## Development with failures

1. **Double subtraction in the factorization (left-looks mixed with
   right-looks).** The first draft wrote left-looking formulas —
   `L[j][j] = sqrt(G[j][j] − Σₖ<j L[j][k]²)` — while ALSO running the
   right-looking trailing update `G[i][i'] −= L[i][j]·L[i'][j]`. The same
   correction was applied twice; the F=3 statement example drove a pivot
   negative (NaN from sqrt) and β came out garbage. Hand-tracing F=3 against
   the dumped L matrix isolated it: the L values after the update step were
   already correct, so any further subtraction was double. Fix: steps
   (a)/(b) use G as-is. **A factorization is either left-looking or
   right-looking — mixing the two formulations double-applies every update.**
2. **fp64→fp32 output reinterpretation.** β was copied with
   `cudaMemcpy(beta, betad, F*4, D2D)` — copying F*4 *bytes* from a double
   array reinterprets double bit patterns as float (12 bytes = 1.5 doubles
   for F=3). The debug dump showed the DEVICE β was perfect (13.9681,
   29.1219, 61.0483) while the output was garbage — the print sat after the
   bad copy. Fix: a device downcast kernel. **cudaMemcpy copies bytes, not
   elements; a dtype change needs a kernel (or a host round-trip).**
3. **Downcast kernel underlaunch.** `ols_f32_kernel<<<1, 128>>>` converts F
   entries — for F=1000, only the first 128 got written; β[128..999] stayed
   zero (the harness's "first zero at 128" was the smoking gun). Fix:
   `<<<(F+127)/128, 128>>>`. Third underlaunch incident this session (RoPE
   grid, gpt2 head-loop were earlier family members) — grid sizing must be
   derived from the element count the kernel is written to cover.

## Verification

- `harness/specs/ordinary-least-squares.cu`: statement example (β ≈ 13.97,
  29.12, 61.05), F=1/n=1, well-conditioned recovery (y = X·β_true + noise),
  F=128/n=4096, perf shape F=32/n=32, and the F=1000/n=2000 stress case —
  all PASS against a CPU fp64 Gaussian-elimination reference at the
  statement tolerance (1e-2 + 1e-2 rel).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu`, best of 5:

| case | time |
|---|---|
| perf shape n=32, F=32 | **0.130 ms** |
| stress n=2000, F=1000 | **601.5 ms** |

The perf shape is launch-latency-bound (5 kernel launches ≈ 0.13 ms).
The F=1000 stress case is dominated by the single-block sequential Cholesky:
~1.7e8 global-memory cell-updates issued by one 1024-thread block with a
sync per column (~1000 syncs), ~10-20 GB/s effective. A tiled multi-block
Cholesky (block per panel, multi-stream) would cut this ~10×, but F=1000 is
far past the perf shape (F=32) and lands inside the correctness envelope;
documented as the next step, rejected for now as complexity without a
statement-mandated perf bar to meet.

## Teaching pass

- **Normal equations + fp64 is the right precision story for OLS.** XᵀX
  squares the condition number; in fp32, a 1e7-conditioned system loses all
  7 digits and fails the 1e-2 tolerance. fp64 Gram + fp64 Cholesky costs
  almost nothing here (F² is tiny next to n·F² staging) and makes the
  statement tolerance trivial.
- **Right-looking Cholesky's whole point is that the trailing matrix is
  always current.** Any formula that re-subtracts historical terms assumes a
  left-looking data flow. Pick one formulation and audit every step against
  it — the failure signature (NaN pivot at small F, garbage β) is
  indistinguishable from conditioning problems until you dump the factor.
- **The debug-dump discipline found bugs 2 and 3 fast:** print intermediates
  at stage boundaries (G, b, L, device β, host β) — the stage where two
  adjacent dumps disagree is the buggy stage. β perfect on device but wrong
  in output = conversion bug; first-zero-at-128 with blockDim 128 = launch
  bug. Both read straight off the dumps.
- **Underlaunch incidents are now a session pattern** (RoPE grid #93, gpt2
  head loop #74, this downcast). Rule: every launch's grid expression must
  reference the same count the kernel's loop bounds do — grep for `<<<1,`
  before committing any N-element kernel.

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **0.1242 ms** (bench.cu perf shape n=32, F=32).
Pathology: three per-call `cudaMalloc`/`cudaFree` pairs (G, bd, betad).
Fixed with one packed cached workspace. Re-bench: **0.1172 ms (-5.6%)**;
the stress shape (n=2000, F=1000) unchanged at 601 ms (cholesky-bound).
CUDA harness bar PASS.
