# fp4-matmul — transcript

## Goal

LeetGPU #89 (hard). NVFP4 GEMM: both operands packed FP4 E2M1 (4 bits,
nibble table {±0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}), high nibble = even k,
low nibble = odd k; per-16-block E4M3 (e4m3fn) scales along K on both
operands; `y = alpha·(x·wᵀ)` in fp16. M,N ≤ 32,768, 16 ≤ K ≤ 32,768.
Perf shape M=2048, N=18432, K=3072 — 232 GFLOP, inputs 37.7 MB packed +
7.1 MB scales, output 75.5 MB fp16.

## Design

The #140 fp8-block-scaled-gemm structure generalized to two LUTs and a
16-element scale block:

- **Two smem LUTs** (16-entry fp4 table + 256-entry e4m3 table, both built
  once per process into `__device__` arrays and staged per block).
- **BK=16 equals the scale block** — each (row, k-tile) pair reads exactly
  one scale byte per row; no intra-tile scale splitting (the #140 BK=16 ⊂
  128-block trick, tightened to its natural floor).
- **Nibble decode in staging**: one thread per packed byte produces TWO
  tile entries (`As[2·kb][m] = hi·sc`, `As[2·kb+1][m] = lo·sc`) — the
  packed format halves the staging loads per element vs fp8.
- A regblock (64×64, 16×16 threads, 4×4 micro-tile, [K][X+1] pad, fp32
  accumulate) with w (N×K) as the transposed B operand; epilogue
  `__float2half(alpha·acc)`.

## Development with failures

1. **The spec's E4M3 scale encoder had a field-bias bug — and it produced
   the first failure.** My hand-rolled encoder stored the raw power-of-2
   exponent in the 4-bit exponent field, but the field is biased:
   `field = e + 7` (the decoder computes `(1+man/8)·2^(field−7)`). Bytes
   for scales in [0.5, 2) landed anywhere in [0x00, 0xFC] — the
   sub-1.0 half wrapped into `0xF8`/`0xFC` (exp field 15) decoding to
   ±256/±448. Signature: `got inf` — a legal-but-huge dot product
   (scales up to 448 × fp4 values up to 6, summed over 32 terms →
   −439,080) overflowed the fp16 output. Verified by a 50k-sample Python
   round-trip: with the bias, worst encode error is 1/16 (3 mantissa
   bits); without, values decode ~16,000× too large. **A hand-rolled
   float encoder must be round-trip tested against its own decoder
   before use — the bias constant is exactly the kind of thing that
   "looks right" until a value below 1.0 hits it.**
2. **The platform's #140 scales are float32 — this problem's are E4M3
   bytes**, so the spec side gains an encode step that #140 never needed.
   Checking the #140 spec confirmed its latent encoder bug was harmless
   precisely because its scales were fp32 (never encoded). Two adjacent
   problems, near-identical names, different scale dtypes.
3. No kernel-side failures — the regblock-with-LUT-staging pattern is
   well-worn by now; all 8 spec cases passed after the encoder fix.

## Verification

- `harness/specs/fp4-matmul.cu`: statement example (hand-checked
  [32, −16; 16, −8]), zero-x (all-zero nibbles), tiny 3×5 K=32, odd tile
  edges 30×50 K=64, negative alpha, 255×100 K=128 (platform functional
  shape), moderate 512×1024 K=1024 (attention-projection shape, α=1/64),
  perf shape 2048×18432×3072 — all sampled cells (64 per case) against a
  CPU double reference at 0.1 + 5e-2·|ref| (the platform's atol/rtol).
  Double reference is exact here: fp4 and e4m3 values are exact in
  double, so the reference measures only the kernel's fp32 accumulate +
  fp16 round.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=2048, N=18432, K=3072, best of 5:

| variant | time | throughput |
|---|---|---|
| dual-LUT regblock, BK=16 = scale block | 29.60 ms | 7.84 TFLOPS |
| + W11 Hilbert-curve tile order | **26.80 ms** | **8.65 TFLOPS** |

**The best GEMM throughput in the repo** (vs 6.89 for #146's two-B-tile
fp32 regblock, 3.21 for #140's fp8). Why fp4 beats fp8 on the same
regblock: half the staging bytes per element (one byte feeds two tile
entries), so the smem/DRAM traffic per FLOP halves while the FMA count
stays identical — the kernel is compute-bound and the staging relief
goes straight to the FMA pipeline. N=18432/64 = 288 column blocks × 32
row blocks = 9,216 blocks — enormous parallelism, same wave effect as
#146. The 7.1 MB of scale bytes ride the staging loops at one byte per
row per 16-k tile — invisible.

Also fixed en route: `harness/perf.sh` never linked the solution
translation unit (`bench.cu` + `util.cu` alone → undefined `solve` at
link); benches had been compiled manually. Now it links
`solution_sm121.cu`/`solution.cu` the same way `test.sh` selects them —
verified against the recorded fp8 (10.92 vs 10.70 ms) and
gated-attention (40.08 vs 39.75 ms) numbers.

## W-technique pass (wafer-techniques.md)

- **W11 Hilbert-curve rasterization: APPLIED, +10%.** Weights 37.7 MB ≈ 1.6×
  the 24 MB L2 — strip waves spill B tiles; the Hilbert order keeps a wave's
  working set 2D-local. 29.60 → 26.80 ms (7.84 → 8.65 TFLOPS).
- W03 KIVI / W04 QuaRot / W05 stochastic rounding: not applicable — the spec
  fixes the NVFP4 format and E4M3 scales (the cache IS already 4-bit with
  block scales); outlier rotation would change the declared quantization.
  W01: each output tile's reduction is inside one CTA — already
  batch-invariant. Others: no KV cache, no sparse pattern in the spec.

## Teaching pass

- **Field bias is the float-encoder bug class.** Every hand-rolled
  floating-point encoder has two constants that must match its decoder:
  the bias and the subnormal floor. The bias error is silent for values
  ≥ 2 (e=1 → field 1 decodes to 2^(−6) — wrong but small); it explodes
  for values < 1 where the raw exponent goes negative and the unsigned
  shift wraps into the exponent field's top range. Round-trip testing
  the encoder against the decoder across the generator's full range
  costs 10 lines and catches it deterministically.
- **fp4's win over fp8 on a scalar (non-mma) pipeline is bandwidth, not
  arithmetic.** Same FMA count, half the staging bytes — the decode LUT
  amortizes to nothing. On tensor cores the ratio would be even larger
  (mma.sync m16n8k64 fp4 doubles the math rate too) — the deferred G36
  step from #140 applies here as future work.
- **BK = scale-block is the free lunch in block-scaled GEMMs**: when the
  k-tile equals the scale block, scale loads hoist to one byte per row
  per tile with zero index arithmetic beyond `k0 >> 4`. Shrinking BK
  below the block size multiplies staging overhead; growing it splits
  scales mid-tile and costs a comparison per element.
- **Adjacent problems with similar names can differ in scale dtype** —
  #140 (fp32 scales) vs #89 (E4M3 bytes). The spec-side consequences
  (encode step, quantization error in the reference) don't transfer;
  re-read the dtype table every time.

## Round 19 — REAL tensor path: NVFP4 via fp8 e4m3 mma emulation (2026-12-09)

The round-19 goal was the REAL tensor-core path for NVFP4. The structural
probes came first, and they close the T11/T14/T19/T24 question for this
box definitively:

**Structural adjudication (raw-PTX probes against CUDA 13.0 ptxas):**

- `tcgen05` (the REAL block-scaled FP4 path): **not supported on
  sm_121f** — ptxas: "Instruction 'tcgen05.alloc' not supported on
  .target 'sm_121f'" (and on sm_100a the same source gets operand-level
  complaints, proving the probe methodology). GB10 has no TMEM/tcgen05.
- Warp `mma.sync` with `kind::mxf4nvf4` / `kind::mxf4` (any shape, any
  scale_vec, PTX 8.7-9.0, targets sm_100f/100a/120f/120a/121f/121):
  **"Unexpected instruction types"** everywhere — the block-scaled fp4
  kinds are tcgen05-only, not warp-mma.
- Warp `kind::f8f6f4`: same rejection on every target. The e2m1
  dtype-triple form (`f32.e2m1.e2m1.f32`) gets ".kind::f8f6f4 modifier
  required" — the parser demands the kind, and the kind doesn't exist in
  the table. **T24's sm_121f family flag is a confirmed structural
  blocker**: nvcc accepts `-arch=sm_121f`, but no fp4 warp mma appears.
- So the ONLY fp8-class tensor instruction on sm_121 is the plain
  dtype-triple **`m16n8k32.f32.e4m3.e4m3.f32`** — it compiles AND runs.
  Rate probes (chained-accumulator methodology, the same one that
  reproduced the w8a8 transcript's 247.6 int8 TF as 237.8 here): fp8
  ~246 TF, fp16 ~122 TF (2x), IMMA control ~238 TF. Uncchained probes
  that reported 3.9-31.6 PF were ptxas folding artifacts (16 asm
  statements -> 4 QMMA in SASS) — discarded.

**The emulation insight that unlocks the problem:** 2x every fp4 value
lands EXACTLY on the e4m3 grid — {0, 1, 1.5, 2, 3, 4, 6, 8, 12} are all
representable (verified by decode(encode(v)) == v on-device). So encoding
X' = 2*fp4(x) as e4m3 makes the fp8 mma compute sum X'W' = 4 * the fp4
dot product EXACTLY (products of e4m3-exact values are exact in the f32
accumulator; a 32-k dot is at most 4608, exactly representable). A full
random-matrix probe vs a double reference: **bad=0**. The per-16-block
E4M3 scales cannot fold into the operands (scale*value is generally
off-grid), so each mma runs ONE 16-block, zero-padded into the k32 shape
(half the k-positions wasted), and the D result is rescaled per block
outside the mma: acc += (sx_b * sw_b / 4) * d. Exactness is by
construction — no tolerance fight at all (the anti-3xTF32 class).

**Fragment layouts were delta-probed on GB10** (single-byte sweeps, the
w8a8/fp8 methodology): A: row = (l>>2) + 8*(j&1), k = (l&3)*8 +
(j>>1)*4 + byte; B: col = l>>2, k = (l&3)*8 + j*4 + byte; D: row =
(l>>2) + 8*(e>>1), col = 2*(l&3) + (e&1). Two probe-caught bugs:

1. **The D-cell scale-index bug (the round's lesson):** the first working
   kernel scaled each mma's D by `s_swB[f*8 + g]` — the STAGING LANE's
   column — but the D cells live at columns `2t + (e&1)`. Unit-scale
   probes PASS with this bug (all scales equal), and the failure signature
   is a constant wrong-ratio per row. The scale index must follow the D
   CELL (`f*8 + 2t + (e&1)`), never the fragment lane. Same class as
   w8a8's "every branch must store both members of a d-pair": the mma's
   data-plane mapping and its D-output mapping are DIFFERENT maps.
2. The half-warp idle staging (128 rows, 256 threads) and per-pass
   zero-fill were pure overhead — two 16-blocks per pass + hoisted
   zero-fill fixed both.

**Variant ladder (perf shape M=2048, N=18432, K=3072, best of 5):**

| variant | time | TFLOPS |
|---|---|---|
| v1: 1 block/pass, branch-chain decode, scalar loads | 38.80 ms | 5.98 |
| v2: 2 blocks/pass | 30.91 ms | 7.50 |
| v4: + zero-fill hoisted | 28.70 ms | 8.08 |
| v5: + arithmetic nib2code (1 ternary vs 7-way chain) | 23.74 ms | 9.77 |
| v6: + uint2 vector packed loads | 17.46 ms | 13.28 |
| v7: + W11 Hilbert tile order | **16.65 ms** | **13.92** |

Official bench (harness/perf.sh, flock): **16.621 ms, 13.95 TFLOPS** vs
the shipped 26.76/8.67 — **-37.9%, 1.61x**. The nibble->code arithmetic
is the fp4 field structure in disguise: for mag>=2, code =
((e+7)<<3)|(m<<2) with e=mag>>1, m=mag&1 (2*fp4 = (1+m/2)*2^e); only
the 0.5 subnormal needs its special case.

**Dispatch:** the tensor path is compiled only for sm_121
(`__CUDA_ARCH__ == 1210` guard; host pass-through `== 0`) and gated
M>=128 && N>=128 — every harness edge shape (tiny, odd-mn, 255x100) and
all sm_90/sm_100 builds keep the exact CUDA-core regblock. CUDA harness
bar 8/8 PASS (perf shape included); multiarch sm_90a/sm_100a/sm_121 all
compile; triton/pytorch legs PASS (mojo leg: pre-existing platform gap —
no /tmp/p2env/bin/mojo in this container, fails on baseline too).

**Left on the table (documented future work):** 4-blocks-per-pass staging
(smem budget allows it), cp.async pipelining (the w8a8 sm_121 carveout
quirk applies), and the staging is still the bottleneck — the mma issue
ceiling (~246 TF, ~123 TF effective with the zero-half waste) is 9x
above the achieved 13.95 TF.

## Round-23 p05 profiling adjudication (2026-12-12, NO-GO — decode is inherent and not redundant)

Round 23 p05 asked to "profile TMEM drain (T18), scale handling, pipeline
depth". TMEM drain does not apply (round 19 established there is no tcgen05 on
this family, so there is no TMEM), and the other two are at the frontier.

### Byte accounting first (the round-25 method, applied early)

Perf shape M=2048, N=18432, K=3072:

| stream | MB |
|---|---|
| x_q (fp4) | 3.1 |
| x_scales | 0.2 |
| w_q (fp4) | 28.3 |
| w_scales | 1.8 |
| y (fp16 out) | 75.5 |
| **theoretical minimum** | **108.9** |

At 273 GB/s that is a **0.40 ms** floor; measured **16.55 ms** = **41.5x** the
bandwidth floor. So this kernel is emphatically NOT DRAM-bound — round 19's
"staging-bound" means *shared-memory* staging, not memory traffic. (This also
retires any "it's at the memory wall" reading of the 13.95 TF number.)

### SASS audit (fp4_emu_kernel, 2240 instrs)

| op | count | share |
|---|---|---|
| LDS | 324 | 14.5% |
| IMAD | 271 | 12.1% |
| FMUL | 200 | 8.9% |
| ISETP | 137 | 6.1% |
| FFMA | 130 | 5.8% |
| LOP3 | 124 | 5.5% |
| **QMMA.16832.F32.E4M3.E4M3** | **32** | **1.4%** |

The tensor op is 1.4% of the stream; the decode and staging dominate.

### Is the decode redundant? (the actionable question)

**No.** The fp4 -> e4m3 decode happens inside the *staging* loop — one thread
per (row, block-of-pair), decoding each nibble exactly once as it is written to
shared memory, not once per output tile. There is no redundancy to remove.

And the decode is not optional: round 19 established that fp4 warp mma is
**structurally absent** on this family (no tcgen05, no `kind::mxf4nvf4`, no
`kind::f8f6f4` on any target), so the e4m3 emulation is the only available
path and its decode cost is inherent to it.

### Everything else is at the frontier

- Tile already **128x128** (`EB4`/`EN4`) with Hilbert rasterization — the same
  geometry that won round-23 p03 elsewhere.
- **76.0% of the fp32 FMA roof** (231.9 GFLOP at 16.55 ms = 14.01 TF).
- Scale handling is per-128-group and applied outside the mma, already minimal.

### Verdict

**NO-GO** — the shipped kernel stands at 16.55 ms / 14.01 TFLOPS. The three
profiled axes are: TMEM drain (inapplicable, no tcgen05), scale handling
(already minimal), pipeline depth (tile and rasterization already at the
frontier). The dominant cost is a software decode that is both inherent to the
only available path and already performed exactly once per element.
