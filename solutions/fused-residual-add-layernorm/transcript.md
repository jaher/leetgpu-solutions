# fused-residual-add-layernorm — transcript

## Goal

LeetGPU #143 (hard). The fused pre-norm block entry: h = x + residual
(saved as `residual_out`), biased mean and rstd saved per row, and
y = (h − μ)·r·γ + β — four outputs in one pass. N ≤ 65,536, C ≤ 16,384,
eps ∈ [1e-6, 1]. The statement explicitly warns "rows may have a large mean
relative to their spread" — the catastrophic-cancellation trap. Perf shape
N=16384, C=4096.

## Design

One block per row (256 threads), h staged in dynamic smem (C·4 bytes, opt-in
to 96 KB — covers C ≤ 24576):

- **Pass 1**: h = x + residual staged + fp64 mean (shuffle butterfly).
- **Pass 2**: fp64 variance ABOUT THE MEAN — never E[h²] − μ², whose
  cancellation at mean/spread ratios of 10⁶ (the big-mean case: values
  1000 ± 0.001) destroys all precision in fp32 and most in fp64.
- Epilogue: rstd, residual_out write, y with γ/β. mean/rstd stored as fp32
  (the statement's dtype).

Single kernel, 4 outputs, one smem round trip — the whole point of the
fusion is that y, residual_out, mean, rstd all come from one read of
x + residual.

## Development with failures

None — single pass through the spec (7/7 on the first run). The design
notes that mattered:

- **The two-pass variance is the statement's explicit requirement** ("in a
  numerically stable way") — the big-mean case (1000 ± 0.001, rstd ≈ 31.6)
  fails immediately with the E[h²] form: var ≈ 1e6 − 1e6 loses all 6 digits
  of the 1e-6 spread. The #131 split-mu (mu_f/mu_c) machinery wasn't needed
  here because the fp64 accumulation of the fp64 mean keeps the pass-2
  differences exact for the statement's ranges (mean 1000, spread 1e-3:
  (h − μ) in fp64 retains ~13 digits).
- The C1 case (single column) makes variance exactly 0 — rstd = 1/√eps —
  pinning the eps handling at its floor.

## Verification

- `harness/specs/fused-residual-add-layernorm.cu`: statement example
  (hand-checked mean 2.5/1.0, rstd 1.1547/316.2278), big-mean (1000 ± 0.001
  — the cancellation trap), big-eps (1.0), negative γ/β ranges, C=1
  (zero variance), moderate, perf shape (8 sampled rows, all four outputs
  checked) — all PASS. Tolerances: y at 2e-4 + 2e-4·|ref| (γ/β-bounded
  magnitudes), residual_out at 1e-4 (pure adds), mean at 1e-4 rel, rstd at
  1e-3 rel (rstd spans 3 orders of magnitude across cases).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N=16384, C=4096, best of 5:

| variant | time | throughput |
|---|---|---|
| one kernel, four outputs | **4.77 ms** | 225 GB/s effective |

1.07 GB moved (read x + residual 268 MB, write y + residual_out 536 MB +
stats) in 4.77 ms — 97% of the 232 GB/s DRAM streaming peak. This is the
purest bandwidth kernel in the repo: the fp64 stats add nothing measurable,
the smem staging round-trip is fully absorbed. Nothing left to optimize.

## Teaching pass

- **"Compute the variance in a numerically stable way" is a spec
  requirement you can fail a test on.** The two-pass form (variance about
  the mean) is the answer; the one-pass E[h²]−μ² form is the trap the
  statement is warning about. When a statement goes out of its way to
  mention numerical stability, there is a test case that fails without it
  (here: big-mean at ratio 10⁶).
- **Fused statistics kernels are bandwidth-bound by construction** — one
  read of the inputs, all derived outputs written once. The 225 GB/s
  figure (97% of peak) is the ceiling; any "optimization" here is really
  about avoiding extra passes, not making the passes faster.
- **fp64 partials for the stats, fp32 for the outputs** — the mean/variance
  need the accumulation precision, but the saved values are fp32 dtype;
  rounding at the store is exact per the statement's contract.
- **The eps range [1e-6, 1] spans three orders of magnitude** — rstd
  responds from ~1/√eps·spread to negligible; the C1 zero-variance case
  and the big-eps case pin both extremes. Parameter ranges in constraints
  are test-space, not decoration.
