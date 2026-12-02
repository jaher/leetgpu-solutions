# linear-attention — transcript

## Goal

LeetGPU #56 (hard). Linear attention (Katharopoulos et al.): O = φ(Q)(φ(K)ᵀV) /
(φ(Q)·Σⱼφ(Kⱼ)) with φ(x) = ELU(x)+1 elementwise. M ≤ 10,000, d ≤ 128, inputs in
[−100, 100]. Perf shape M = 10,000, d = 128.

## Design

The associativity that makes linear attention O(M·d²) instead of O(M²·d):
compute the (d × d) summary ONCE, then every query row is a matvec —

1. **`la_phi_kernel`** — φ applied to Q and K in one elementwise pass
   (`x > 0 ? x+1 : exp(x)`; the exp branch is exact for the negative half).
2. **`la_kv_kernel`** — KV = φ(K)ᵀ·V regblock (d × d output, K-dim = M):
   the A-side stages phiK TRANSPOSED (`As[kk][m1] = Kp[gk·d + gm1]` —
   consecutive output rows read consecutive elements of one phiK row:
   coalesced). fp32 math, fp64 write-out.
3. **`la_ksum_kernel`** — column reduction over M rows, fp64.
4. **`la_output_kernel`** — thread per output element: num = φQ·KV row dot
   (d ≤ 128 scalar steps) and den = φQ·ksum dot, then the division.

fp64 in KV/ksum (M-term sums up to 10,000 with values up to φ(100)·100 = 10⁴
— products to 10⁶, sums to 10¹⁰: fp32's 7 digits would leave 3).

## Development with failures

1. **The transpose-mapping muddle (design-stage).** The first draft tried to
   force KV = φ(K)ᵀV into the A·Bᵀ gemm template and spent a comment block
   arguing with itself about which operand is transposed. The clean statement:
   KV[k][c] = Σₘ φK[m][k]·V[m][c] is an A·B-form product with A = φKᵀ — and
   staging A-transposed directly (`As[kk][m1] = Kp[gk·d + gm1]`) IS the
   transpose, no materialization needed. **When a GEMM mapping needs three
   sentences of "wait, which operand," write the elementwise definition of
   one output cell first and derive the staging from it.**
2. The `kk_idx(k)` typo from the muddle (caught at compile).
3. No runtime failures — all 9 spec cases passed on the first run after
   compilation.

## Verification

- `harness/specs/linear-attention.cu`: both statement examples (hand-checked
  2.8461537 = 37/13), M=1, negative-dominant K (exp branch), full-range
  extremes (±100), odd d, d=128 max, moderate, perf shape (8 sampled rows,
  full O(M·d²) reference) — all PASS at 2e-3 + 2e-3·|ref| against a CPU
  double reference.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=10,000, d=128, best of 5:

| variant | time | throughput |
|---|---|---|
| phi + KV regblock + ksum + output | **5.33 ms** | 0.12 TFLOPS (0.66 GFLOP) |

The TFLOPS figure is misleading — the workload is 90% bandwidth and small
dots: the output kernel does M·d² = 1.6e8 scalar FMAs with per-thread
d-length dots over KV rows (stride-d reads, L2-resident since KV is 128 KB).
The O(M·d²) scaling is the entire point of linear attention: at M=10,000
this is 0.66 GFLOP vs softmax attention's 2·M²·d = 3.3 TFLOP (5000×) —
the per-token cost is constant in sequence length. A regblock for the
output stage would lift the GEMM-rate numbers but the kernel is already
bandwidth-floor-bound (Qp read M·d times... actually once per output
element: M·d·d reads = the real cost). Documented: a (M,d)-row × (d,d)
regblock for `num` would coalesce; 5.3 ms is within family range.

## Teaching pass

- **Linear attention's speed is algebraic, not architectural.** Moving the
  parentheses — (φQ)(φKᵀV) instead of a per-query Σⱼ — collapses the
  quadratic dependency into one (d × d) summary. The GPU implementation is
  then trivially two small GEMMs and an elementwise kernel; no flash-style
  online machinery exists because there's no softmax normalization coupling
  the rows (the denominator is also a per-row d-dot over the SAME summary).
- **φ(x) = ELU(x)+1 guarantees positivity** — the denominator φ(Q)·Σφ(Kⱼ)
  is a sum of positive products (no cancellation, no sign flips), which is
  why the division is stable and fp32-safe once the numerator/denominator
  are computed with adequate accumulation precision.
- **Stage transposes in the regblock, not in memory.** The A-transpose
  needed by KV is one changed indexing expression (`Kp[gk·d + gm1]`) — a
  materialized transpose would cost an extra d²·M... nothing here, but the
  habit matters for the big cases (#53's S matrix transpose measured a
  real 60% regression).
- **fp64 where the sum exceeds fp32's integer-ish range**: 10⁴ terms of 10⁶
  magnitude products — the reference-class rule (double ref ↔ fp64 kernel
  accumulation) applied exactly as in kmeans/OLS/PPO.

## M02 sweep (2026-12-02)

float4 Kp/V loads along d (16B-aligned, four scalar smem stores per load
because the +1-padded As/Bs rows break 16B store alignment): bench measures
5.428–5.459 ms vs the 5.33 ms scalar baseline — a consistent ~2% REGRESSION
(predication overhead exceeds the coalescing win at GB=64/d=128 tile sizes).
REVERTED to the scalar staging; M02 verdict for this kernel: evaluated no-win.
