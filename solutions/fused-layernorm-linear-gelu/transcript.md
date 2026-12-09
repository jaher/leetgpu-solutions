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

## Round 21 — tensor path (2026-12-09): 3xTF32 with the EXACT LN SPLIT
The round-18-era rejection ("tf32 re-loses the −1000-offset precision")
assumed the LN fold stays inside the A operand. The split dissolves that:
normalize the FACTORS, not the product —

    xhat·W = [(x−µ)·rstd] · [diag(γ)·W] + (β·W)    and h = a'·W' + h0 + bias

- `a'[i][k] = ((x−µf)−µc)·rstd_i` — the split-µ fold WITHOUT γ/β: fp32,
  O(1) magnitude, no offset. Staged per k-block tile straight from x
  (fold in the staging load; x never materialized).
- `W'[k][n] = γ[k]·W[k][n]` — one fp32 elementwise pass (0.55 ms at
  4096², cached per (W, γ) pointer pair).
- `h0[n] = Σ_k β[k]·W[k][n] + bias[n]` — fp64, one block per column
  (0.64 ms): exactly the double reference's own sum, error-free by
  construction.
- Gate: M ≥ 128 && N ≥ 128 && K ≥ 32 → tensor kernel; everything smaller
  keeps the exact fp32 regblock (partial tiles are exact via zero-padded
  edge strips — pure size threshold, the muon/matrix-mult rule).

**Accuracy probes** (/tmp/fllg21, double LN/GEMM/GELU reference, bar
2e-3 + 2e-3·|ref|): plain tf32 on the split operands FAILS (worst
err/bar 5.3 at 256×4096×256, 7.7 at 128×8192×128). 3xTF32 with the
exact per-block merge structure: worst err/bar 0.005–0.010, **0 bad
cells** at 256×512×256, 128×2048×128, 64×4096×64, 512×1024×256,
512×4096×512, 256×8192×256 — the same class as the shipped fp32-seq
kernel's own accumulation noise. The GELU saturation (|h|>3 → slope
<1e-3) plus the offset-free a' is what holds it at fp32-seq level.

**Bug found and fixed (crash-class caught by probes before any bench):**
the first epilogue added `h0[gn]` (the EVEN column's h0) to BOTH members
of each D-fragment pair — every ODD output column got the wrong bias
term (7606/16384 bad at the 128² probe; error map showed a strict
odd-column stripe; a GELU-inversion + source-column scan pinned it to
`gelu(h[n]+h0[n−1])`, 2752/2752 match). Fix: the adjacent-pair rule
applies to h0 too — the odd member adds `h0[gn+1]`. The muon/gate-up
kernels never hit this because their epilogue stores raw accumulators,
not accumulator + per-column-scalar.

**Measured (GB10, best of 5 under flock, nvcc -O2 -arch=sm_121):**
shipped fp32 regblock 26.18 ms (5.3 TF) → **3xTF32 tensor path
16.05-16.6 ms (8.3-8.6 TF)** — **−37.8%**. The A staging runs through
registers (the fold forces scalar loads + `st.shared`; cp.async is kept
for W'), which is why this lands at 8.3 TF vs the pure-GEMM 13.3-13.5
TF of the gate-up/FLCE kernels — the fold's gather eats ~40% of the
tensor rate, still a 1.6x whole-problem win.
- sm_90/sm_100: no tensor path (mma.sync tf32 ptxas-rejected there);
  `solve()` forwards to `ln_cuda_core_solve` (the exact fp32 regblock).
- harness: all 5 cases PASS (example, offset−1000, K=8192, odd edges,
  perf 4096³); multiarch sm_90a/sm_100a/sm_121 compile OK; triton and
  pytorch still PASS (mojo: pre-existing platform gap, no mojo binary in
  /tmp/p2env).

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
- A rejected-on-accuracy design can come back when the algebra moves the accuracy
  problem: the tf32 rejection was really "tf32 × the −1000 offset" — factoring the
  LN out of the GEMM operands (a'·W' + h0) removes the offset from the tensor
  operands entirely, and 3xTF32 then measures at the fp32-seq noise floor.
- Epilogue pair rules apply to EVERY per-column quantity, not just the accumulators:
  any epilogue that adds a per-column vector (bias, h0, scales) must index it per
  member of the D-fragment pair — reusing the even member's index for both is
  invisible on uniform data and a strict odd-column stripe on real data.
