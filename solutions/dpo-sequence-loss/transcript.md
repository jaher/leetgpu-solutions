# dpo-sequence-loss — transcript

## Goal

LeetGPU #108 (medium). DPO loss over B preference pairs: per entry,
`z = β·((ℓ⁺ − ℓ⁻) − (ℓ⁺ref − ℓ⁻ref))`, `output[0] = mean(softplus(−z))`.
B ≤ 65,536; perf shape B = 65,536 (four 256 KB arrays — 1 MB total). The
statement explicitly demands the STABLE softplus formulation.

## Design

The #107 two-kernel fp64 reduction skeleton, one elementwise change:

- **`dpo_partial_kernel`** — thread per batch entry: two margin differences
  (fp64 casts of fp32 inputs), scaled by β, then the branch-stable softplus
  of −z: `z ≥ 0 → log1p(exp(−z))`; `z < 0 → −z + log1p(exp(z))`. The split
  keeps the exp argument ≤ 0 on both branches — exp never overflows, and
  the `−z + log1p(...)` branch degenerates gracefully to −z for very
  negative z (log-sigmoid ≈ 0 loss → softplus ≈ linear tail).
- **`dpo_final_kernel`** — single block folds fp64 partials, scales by 1/B.

Sequence log-probabilities are unbounded in practice (statement says only
"finite"); the z-huge/z-tiny harness cases push z to ±500, where the naive
`log(1 + exp(−z))` overflows to inf for z = −500 (exp(500) = inf).

## Development with failures

None — the #107 skeleton transferred directly and all 7 cases passed on
the first run. The stability split was designed in, not debugged in; the
harness cases exist to prove it (z-tiny returns exactly 503.5 = mean of the
linear tails — a naive formulation would return inf or NaN).

## Verification

- `harness/specs/dpo-sequence-loss.cu`: statement example (0.6700199), z=0
  (log 2 = 0.6931472 exact), z = +500 (loss → 0), z = −500 (linear tail,
  503.5), nonzero reference margins, moderate B=4096, perf shape B=65536 —
  all PASS at 1e-5 + 1e-5·|want| against a CPU double reference using the
  same stable split.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at B = 65,536, best of 5:

| variant | time |
|---|---|
| partial + final reduce | **0.0594 ms** |

1.05 MB of input in 59 µs — this is the two-launch floor (≈ 25-30 µs each),
not a bandwidth number; the "GB/s" figure is meaningless at this size. A
single-kernel grid-wide atomicAdd version would shave one launch, at the
cost of fp64 atomic contention on the output scalar. At B = 65,536 the
whole problem is 1 MB — launch overhead IS the performance envelope.

## Teaching pass

- **softplus stability is a two-branch rule, not an intrinsic.**
  `log1p(exp(x))` overflows for x > 88 in fp32 (and much earlier in the
  argument's useful range for fp32 exp); the split `x ≤ 0 → log1p(exp(x))`,
  `x > 0 → x + log1p(exp(−x))` keeps every exp argument non-positive. The
  same split shows up in cross-entropy, KL, sigmoid-based losses — one
  helper, memorize the shape of it.
- **Sequence log-probs are NOT bounded like token log-probs.** Token-level
  log-probs sit in [−88, 0]-ish; sequence sums reach ±thousands. Constraint
  sections that say "finite" without bounds (vs #107's explicit ±16) are a
  signal to design for the extreme path — the harness z ± 500 cases are
  the proof the design handles it.
- **Small-problem performance is launch-count performance.** Two launches ≈
  60 µs regardless of the 1 MB payload. When the input fits in L2 (or is
  this small), collapsing kernels matters more than any bandwidth
  optimization inside them.
- **The #107/#108 pair shows the value of a reduction skeleton** — same
  two-kernel fp64 structure, different elementwise core, zero new bugs.
  Building the pattern once (LCE loss, then KL, then PPO, now DPO) makes
  each subsequent scalar-loss problem a 20-minute solve.

## Efficiency sweep round 6 (2026-12-05)

Baseline re-measure: **0.0587 ms** (bench.cu at B=65,536). Pathology:
per-call `cudaMalloc`/`cudaFree` of the double partials buffer. Fixed
with the cached-workspace pattern. Re-bench: **0.0564 ms (-4%)** — small
in absolute terms but the kernel is only 0.056 ms total, so the malloc
pair was ~4% of the wall. CUDA harness bar PASS.
