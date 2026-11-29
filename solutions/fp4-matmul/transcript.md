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
