# Fused LayerNorm + Linear + erf-GELU — transcript

## Goal
y = gelu_erf(LN(x)·W + b): LayerNorm (biased variance) of each row of x (M×K), then a
K→N linear projection with bias, then exact erf-based GELU. Perf shape 4096³ (137
GFLOP, 200 MB of I/O); x may carry a large common offset (≈ −1000).

## Design (shipped)
Two kernels, the LN never materialized:

1. **stats** — one block per row, dynamic smem (K floats, opt-in raised for K=8192):
   two passes over the staged row (mean, then variance about the mean — never
   `x²−µ²`, which is what the −1000 offset punishes). The whole reduction path is
   double (per-thread partials, warp shuffles, smem partials); emits split means:
   `mu_f` (fp32) + `mu_c` (fp64 residual), plus `rstd`.
2. **GEMM** — the proven regblock shape (64×64 tile, 4×4 register micro-tile, padded
   smem) with the LN fold applied while STAGING the A tile, all fp32 via split-µ:
   `(x − mu_f) − mu_c` is exact small-subtraction (x−mu_f ≈ O(1) survives Sterbenz;
   mu_c restores µ's fp32 rounding), so xhat carries no row-systematic shift.
   Epilogue: `h + bias[n]`, then `0.5h(1 + erff(h/√2))`.

## Development (failures and fixes)
- **fp32 stats lost the offset (0.0168 worst error).** The first version accumulated
  mean/variance in fp32: µ near −1000 has fp32 resolution 6e-5, and a per-row
  systematic µ error multiplies the row-sum of gamma·W in the GEMM — not a random
  walk, a coherent shift. 16,774 outputs at the perf shape exceeded tolerance.
  Measured the amplification chain on a debug kernel: |µ err| = 1.07e-4.
- **Double stats with fp32 hand-offs still leaked (3e-4 → 3e-5).** Per-thread partials
  went double but the warp partials were cast to float in smem — reintroducing the
  error the doubles existed to remove. All-double through the shuffle and smem got
  the reduction clean, but the final `mu[row]` float store still rounds at 6e-5, and
  K2's fp32 fold consumed that rounded µ.
- **Split-µ (shipped).** Keep µ in double inside the stats kernel, emit
  `mu_f + mu_c` (fp64 residual as a float); K2 folds `(x − mu_f) − mu_c` in pure
  fp32. GEMM staging dropped from double math (41.4 ms — doubles throttle the
  memory-bound staging loop) back to fp32: **26.2 ms**.
- First spec draft compile errors from renaming the µ buffers (kernel signature vs
  launch args desynced during the split-µ edit) — mechanical fixes.

## Verification
- `./harness/test.sh fused-layernorm-linear-gelu` → **PASS**: statement example
  (hand-checked), offset −1000 rows, K=8192 (smem opt-in limit), odd M/K/N edges,
  perf shape 4096³ — double-precision reference, tolerance 2e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral CUDA-core GEMM; the fp32
  fold makes tensor-core WMMA tempting but tf32's 10-bit mantissa re-loses the
  offset precision — rejected, see checklist).

## Benchmarks (GB10, 2026-11-29, M=K=N=4096, best of 5)
- double fold in GEMM stage: **41.4 ms** (3.32 TFLOPS) — fp64 throttles staging.
- split-µ fp32 fold (shipped): **26.2 ms** — **5.25 TFLOPS**, 1.58x.
- **Checklist**: regblock/padded-smem ✓ (the matrix-multiplication design); fusion ✓
  (LN folded into staging, no materialized xhat — 200 MB vs 470 MB unfused);
  vectorized I/O — evaluated: the A-stage reads are scattered by the fold's row
  indexing, float4 blocked; tensor cores — evaluated and rejected: tf32 mantissa
  (10 bits) re-loses the −1000-offset precision the split-µ scheme preserves.
- Stats pass is ~1 ms (256 MB re-read); the GEMM dominates.

## Teaching pass
- "Large common offset" in a LayerNorm problem is a precision trap, not a math trap:
  the fix is subtracting the mean before squaring AND keeping the mean exact enough
  that the GEMM's fold doesn't inherit a per-row bias. µ's fp32 rounding (6e-5 at
  magnitude 1000) is the enemy; the split-µ residual (`mu_f + mu_c`) is the standard
  compensated-sum trick applied to a scalar.
- Where the error amplifies matters: a per-row systematic error in the A-tile becomes
  a row-sum of gamma·W in the output — coherent, not random. The same absolute error
  applied randomly would be sqrt(K) smaller.
- Doubles on a consumer GPU are 1/32 rate: a handful of double ops per staged element
  is enough to cost 1.6x on a GEMM. Keep doubles in the tiny statistics kernel;
  compensate-split so the hot kernel stays fp32.
