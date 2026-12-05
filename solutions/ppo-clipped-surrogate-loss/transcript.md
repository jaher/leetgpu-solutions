# ppo-clipped-surrogate-loss — transcript

## Goal

LeetGPU #107 (medium). PPO's clipped surrogate objective as a scalar loss:
per token `r = exp(logpi − logpi_old)`, `L = min(r·A, clip(r, 1−ε, 1+ε)·A)`,
`output[0] = −mean(L)` over B×S. B ≤ 256, S ≤ 16,384 (4.19M elements at perf
shape). The `min` is the whole algorithmic content — it picks the less
optimistic branch for either sign of advantage.

## Design

Two-kernel reduction (the house pattern):

1. **`ppo_partial_kernel`** — thread per element: compute r via `__expf`
   (the statement guarantees `logpi − logpi_old ∈ [−16, 16]`, so exp is
   finite in fp32 and the fast intrinsic's ~2⁻²¹ relative error is inside
   the 1e-4 scalar tolerance), clamp, `min`, accumulate L in **fp64** per
   thread; warp butterfly + smem partial per block.
2. **`ppo_final_kernel`** — single block folds the per-block fp64 partials,
   negates, scales by 1/(B·S), writes `output[0]`.

fp64 accumulation over 4.19M terms is the same insurance as kmeans/OLS: the
scalar result needs ~7 significant digits for a 1e-4 absolute tolerance, and
fp32 block-partials would burn 3-4 of them on sum ordering alone.

## Development with failures

None — single pass. The design notes that mattered:

- **The example arithmetic pins the min semantics**: for A = 1.3-clipped
  positive, min picks the CLIPPED value (1.2 not 1.3); for A = −2 with r
  clipped UP to 0.8, min picks −1.6 = r·A (the unclipped side) — the min
  flips which branch wins depending on the sign of A. A naive
  "clamp the ratio then multiply" (without min) fails the negative-advantage
  case; the harness covers both signs plus the zero-clip (ε=0) degenerate.
- **`fminf(r*a, rc*a)` vs `fminf(r, rc)*a` are NOT interchangeable** — the
  former is the statement formula (min of products), the latter factors the
  min through the multiplication. They agree when A > 0 but differ when
  A < 0 (min(a·c, b·c) = c·min(a,b) only for c ≥ 0). The kernel implements
  the statement form.

## Verification

- `harness/specs/ppo-clipped-surrogate-loss.cu`: statement example (exact
  0.075), zero-clip ε=0, log-ratio extremes at ±16 (values ~3.9e13 — exp
  near the fp32 finite edge), all-negative advantages (min picks unclipped),
  moderate, perf shape (256×16384, sum ≈ 0.0008 near zero — the
  cancellation-tolerant fp64 accumulation matters exactly here) — all PASS
  at 1e-4 + 1e-4·|want| against a CPU double reference.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at B=256, S=16384, best of 5:

| variant | time | throughput |
|---|---|---|
| partial + final reduce | **0.201 ms** | 250 GB/s effective |

50 MB streamed in 0.2 ms — at the DRAM streaming peak (231-232 GB/s). This
is the fastest large-input reduction in the repo; nothing to optimize.

## Teaching pass

- **`min` of products ≠ product of mins.** PPO's surrogate is
  `min(r·A, r̂·A)` — written that way because A's sign decides which branch
  the min takes. Factoring to `min(r, r̂)·A` silently breaks negative
  advantages. When a loss formula is quoted from a paper, transcribe the
  expression tree literally, then simplify only if the algebra is
  sign-safe.
- **fp64 accumulators for near-zero scalars.** The perf-shape answer is
  0.0008 — a near-perfect cancellation of ~4M terms of ±1. fp32
  accumulation would inject ~1e-3 noise INTO a 1e-4-tolerance result. The
  absolute tolerance vs the accumulation-noise scale relationship (from
  #59-family) applies doubly when the answer itself is the cancellation
  residual.
- **`__expf` is safe under an input-domain guarantee.** The statement
  bounds the exponent argument to ±16 — read constraint sections as
  permission slips for fast intrinsics: |x| ≤ 16 keeps `__expf`'s error
  ~1 ulp of the fp32 result, invisible under a 1e-4 scalar tolerance.
- **Two-stage fp64 reductions are the house pattern for scalar losses**:
  per-thread fp64 partial → warp butterfly → block smem → global partials →
  single-block final. Every scalar-reduction problem in this repo
  (LCE loss, KL divergence, this) uses the same skeleton.

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **0.1949 ms** (bench.cu at B=256, S=16384; 258 GB/s).
Pathology: per-call `cudaMalloc`/`cudaFree` of the double partials buffer.
Fixed with the cached-workspace pattern. Re-bench: **0.1916 ms (-1.7%,
263 GB/s)**. CUDA harness bar PASS.
