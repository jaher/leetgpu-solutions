# FP8 block-scaled GEMM — transcript

## Goal
y (fp16) = (dec(x_q)·xs) × (dec(w_q)·ws)ᵀ with E4M3 operands and per-128-element fp32
block scales. Perf shape M=2048, N=4096, K=4096 (34.4 GFLOP in fp32 accumulate;
16.8 MB of fp8 input). fp32 accumulation mandated (no TF32/fp16 operands).

## Design (shipped)
The regblock SGEMM with E4M3 decode folded into staging:

- **256-entry decode LUT** built once per process by a tiny kernel (`__device__ float
  e4m3_lut[256]`), mirrored into smem per block (1 KB).
- **BK=16 never straddles a 128-element scale block**, so each (row, k-tile) pair has
  exactly one scale — hoisted per-tile into smem (`s_xs[FBM]`, `s_ws[FBN]`, one global
  read per row per tile instead of per element).
- Staging sweeps **consecutive k along each row** (`m = idx / FBK, k = idx % FBK`) so
  the byte loads coalesce into 16-byte runs, then writes the transposed smem tile.
- Epilogue: fp32 accumulator → `__float2half`.

## Development (failures and fixes)
- **fp16 overflow in the spec's random data.** The first spec filled x_q/w_q with
  uniform random bytes: E4M3 values reach 448, scales up to 4 → per-element products
  ~3.7e6 and K-sums to 3e8 — **beyond fp16's 65504 max**, so the GPU wrote inf while
  the double reference showed the "correct" 332682. A staged debug (LUT standalone ✓,
  direct kernel vs CPU ✓, accumulator dump = exactly the CPU value) isolated it: the
  kernel was right, the TEST DATA was unrepresentative — the platform must draw
  payloads whose block-scaled products stay in fp16 range. Fixed the spec to encode
  N(0,1) values into E4M3 (realistic quantized-activation distribution).
- **Staging efficiency (three measured steps):** global-LUT + per-element scale reads:
  29.5 ms (1.17 TFLOPS) → smem LUT + hoisted per-row scales: 17.7 ms (1.95) →
  coalesced byte loads along rows: **10.70 ms (3.21 TFLOPS)** — 2.75x cumulative.
- Includes fixes (stdint/uint8_t in header, half ternary in spec) — mechanical.

## Verification
- `./harness/test.sh fp8-block-scaled-gemm` → **PASS**: statement example (hand-checked
  [256, −128; 128, −64] with scales 1), N(0,1)-encoded random with varied scales,
  odd M/N tile edges, 1×1, perf shape — double-precision block-accumulating reference,
  tolerance 0.05 + 2e-3·|ref| (fp16 output granularity).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (fp32 regblock; tensor cores with fp8
  operands would need mma.sync m16n8k32 with e4m3 on sm_89+ — CUDA 13 compiles it on
  sm_121, but the challenge's fp32-accumulate mandate and the regblock's margin made
  the CUDA-core path the shippable baseline; noted as future work).

## Benchmarks (GB10, 2026-11-29, M=2048 N=4096 K=4096, best of 5)
- global LUT + per-element scales: 29.48 ms (1.17 TFLOPS)
- + smem LUT + hoisted scales: 17.67 ms (1.95)
- + coalesced byte staging: 10.70 ms (3.21 TFLOPS)
- + W11 Hilbert-curve tile order (shipped): **8.93 ms** — **3.85 TFLOPS**, 3.3x cumulative
  over the first correct cut.
- **Checklist**: regblock fp32 GEMM ✓; smem LUT ✓; per-row scale hoisting ✓; coalesced
  byte loads ✓; tensor-core fp8 MMA — evaluated: CUDA 13 exposes mma.sync e4m3 on
  sm_121 and would be the next big step, deferred as an arch specialization; smem
  swizzle — the decode LUT occupies 1 KB and the tiles are already padded, bank
  conflicts on the transposed write remain a minor cost.

## W-technique pass (wafer-techniques.md)

- **W11 Hilbert-curve rasterization: APPLIED, +20%.** Weights 16.8 MB + inputs
  16.8 MB = 33.6 MB ≈ 1.4× the 24 MB L2; the Hilbert order keeps a wave's tile
  set 2D-local. 10.70 → 8.93 ms (3.21 → 3.85 TFLOPS).
- W05 FP8 stochastic rounding: rejected — the spec's scales and reference fix
  round-to-nearest semantics; stochastic rounding would change the declared
  numerics (and the harness tolerance passes without it). W04: the spec fixes
  the E4M3 payload layout — a Hadamard rotation would change what the scales
  mean. W01: one CTA per output tile — batch-invariant by construction.

## Teaching pass
- Block-scaled quantized GEMM = a decode pass fused into the GEMM's staging. The three
  levers, in the order they paid: move the LUT to smem, hoist the per-row scale (its
  index is constant across a k-tile — BK must divide the scale-block size), coalesce
  the byte loads along the operand rows. Together: 2.75x.
- BK dividing the scale block (16 | 128) is what makes per-tile scale hoisting legal —
  a BK that straddled a 128 boundary would need two scales per tile and a split
  accumulator.
- When a low-precision output format (fp16) bounds representable results, THE TEST DATA
  must respect that bound: uniform random fp8 payloads produce ~1e6 sums that no fp16
  can hold — the GPU was right, the distribution was wrong. Realistic payloads
  (N(0,1)-encoded) are what the platform necessarily uses.

## T51 evaluation round: mma.sync e4m3 tensor path (2026-12-01, rejected)

Built the full raw-e4m3 mma.sync kernel (T51): raw fp8 bytes staged in smem,
mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32 (fp32 accumulate), per-128-block
scale fold into the accumulator. Fragment layouts verified with delta probes
(single-1 e4m3 sweeps); the minimal M=2/N=2/K=128 example matched the
hand-computed [256,-128;128,-64] exactly.

Toolchain + silicon findings (all measured):
- mma.sync m16n8k32 e4m3 compiles on sm_90a, sm_100a AND sm_121 — the
  densest path is available everywhere on this CUDA 13.0 toolchain.
- GB10 QMMA write-back hazard: at -O2 the FFMA consumers reading the mma
  accumulator return stale zeros nondeterministically (the same binary gave
  0 and 256 on identical data across runs). Isolated via stage-by-stage
  dumps: tacc (the mma result) was always correct at the mma→mma chain, but
  acc-after-fold read 0 even when the eventual output was right. Hoisting
  all scale LDGs before the QMMA loop fixed 1-block shapes at every -O
  level (16/16 runs) but the perf shape (concurrent blocks) still failed
  (1272/8M elements wrong). Smem round-trips, bar.warp.sync, and QMMA-drain
  dummy mmas all failed to restore ordering.
- Verdict: the fp32-LUT regblock (8.86 ms / 3.88 TFLOPS) stands; the e4m3
  path is recorded as blocked on the QMMA hazard. Revisit with a newer
  CUDA/toolchain or after ptxas fixes the D-source overlap emission.
