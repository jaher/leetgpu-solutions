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

## Round-21 (2026-12-09) — restructure, tensor NO-GO, 5.372 -> 1.141 ms

The round-21 mandate was "tensorize the phi-KV and KV-phi GEMMs." The
tolerance gate came first and it is a hard NO — but the adjudication
redirected the effort to the actual bottleneck, and the problem still lands
a 4.7x.

### Tolerance gate: tensor NO-GO with numbers

Bar: 2e-3 + 2e-3|ref| against a CPU double reference (spec's own
protocol). The num/den ratio is ~1 in magnitude (phi outputs are positive,
den = phiQ·ΣφK ~ 1e2-1e3, num similar), so the bar is effectively
ABSOLUTE at ~2e-3 on outputs of magnitude ~1e-1..1e2 — the output must be
as exact as fp64. Probe (/tmp/la21/probe_tol.cu, both GEMMs in the
candidate precision, den/ksum fp64 as in every design):

| variant | result at M=1000..10000, d=32..128 |
|---|---|
| plain tf32 | 100% of cells bad, worst 321-440x over bar |
| 3xTF32 (T52 split scheme) | 100% of cells bad, worst 321-473x over bar |

tf32's 2^-11 operand rounding is ~30x the bar BEFORE any accumulation;
3xTF32's 2^-21-per-product residual is still ~2^-11 on the KV summary (KV
elements ~1e7-1e8, so 2^-11 relative ~1e-4 absolute on num), and the
denominator has NO cancellation to hide it (all-positive sums). Control: the
fp64 pipeline measures 0/1408 bad, worst 7.6e-6 — the probe framework is
sound, the failure is real. **No tensor-core path can meet this bar; the
fp64-exact KV/ksum summary is load-bearing.**

### Where the 5.37 ms actually was (stage timing, /tmp/la21/stage_times)

| stage | time |
|---|---|
| phi | 0.031 ms |
| KV = phiKᵀ·V regblock (fp64 out) | 0.747 ms |
| ksum | 0.040 ms |
| output (thread-per-element, num dot + den dot per element) | 3.187 ms |

Plus ~1.05 ms of per-call cudaMalloc/Free (5 pairs; malloc_probe measured
4.12 ms kernels-only vs 5.02 ms with allocator — and the round-8
"NEGLIGIBLE, 4+ mallocs ~1.5%" verdict was measured against a 5.3 ms wall
where the OUTPUT kernel dominated; it was scale-dependent, exactly as the
round-18 memory says).

The output kernel recomputed the row's den dot for EVERY (m,c) element —
d² scalar FMAs per row, 2·1.28e8 total. The num dot is a GEMM the file
already had a regblock kernel for (la_num_kernel — shipped dead code since
the original implementation: "a regblock for num would coalesce... 5.3 ms
is within family range"). The den dot is one d-dot PER ROW, not per element.

### The restructure (shipped)

1. **num = phiQ·KV via la_num_kernel** (64x64/4x4 regblock, fp32 reg
   accumulators). Accuracy: the k-dim is d <= 128 — the fp32 register sum
   of <= 128 products with |phi| <= 101 is exact to <2^-20 relative
   (reassociation only, no precision loss vs the fp64 dot it replaces —
   both round once at the fp32 store). KV's fp64 value is rounded to fp32
   ONCE by la_cast_kernel — the same single rounding the old kernel's
   (double)num -> (float) quotient performed. Measured 0 bad cells at
   every harness shape, worst |err| 7.6e-6 vs the 2e-3 bar.
2. **den = phiQ·ksum once per row** — 32 lanes split the d-dot, fp64
   partials, one shuffle reduce (0.004 ms; the same arithmetic the old
   kernel did 128x per row).
3. **divide+scatter epilogue** — pure elementwise O = num/den (0.012 ms).
4. **Workspace caching** (muon-optimizer pattern): static buffers grown on
   demand; the den row values live in M floats of slack past the num
   matrix.

### Failure caught by the harness (the grid-coverage bug)

First candidate run: neg-K (M=32) FAILED with inf. Mechanism: the den
kernel's grid was (M+255)/256 blocks × 256 threads = 8 warps/block → for
M=32 ONE block covers rows 0-7; rows 8-31 read den = 0 (uninitialized
slack) → num/0 = inf. Exactly the "probe must cover the M not divisible by
the block" class. Fix: rows-per-block = warps-per-block explicitly
(LA_DEN_WPR=8), grid = ceil(M/8) — every row's warp exists, m >= M guards
the tail. After the fix: harness 9/9 PASS (all shapes incl. M=1, odd d,
neg-K, d=128, perf-shape).

### Numbers

| variant | e2e best-of-5 |
|---|---|
| shipped (round-18 state) | 5.372 ms |
| kernels only, old structure (pre-alloc) | 4.123 ms |
| restructured + workspace caching | **1.141 ms** |

-79.2%. The remaining 1.14 ms: ~0.75 ms is the phiKᵀ·V fp64-out regblock
(the M-dim GEMM whose k-loop streams 5.1 M rows of phiK+V through a 4-row
tile — traffic-bound at 64x64 tiles, and the fp64 KV write-out serializes
the epilogue), ~0.19 ms the num regblock, ~0.03+0.04+0.01 the three small
kernels. The KV kernel is the next lever (wider tiles / cp.async staging /
fp32-accum + fp64-fixup hybrid), not taken this round.

**Teaching note:** the round-21 queue table said "the phi-KV and KV-phi
GEMMs are tensorizable" — they are STRUCTURALLY GEMMs, but the tolerance
gate vetoes the tensor cores outright. The real win was recognizing that a
"per-element dot" kernel is a GEMM + a per-row reduction in disguise: the
file's own dead la_num_kernel was 16x faster than the loop it was written
next to, and the per-row den extraction is worth another 1.5x. When the
mandated optimization (tensorize) is gated out, TIME THE STAGES before
writing a no-go — the adjudication numbers point at the actual lever.
