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

## Round 19 — REAL e4m3 tensor path: the "QMMA hazard" was a layout bug, SHIPPED

### Baseline re-measure (flock, best of 5)

The shipped fp32-LUT regblock: **8.863 ms / 3.88 TFLOPS** (recorded 8.93;
reproduces within noise).

### Structural adjudication (carried over + extended this round)

- No tcgen05 on sm_121f (probed in the fp4 round; `tcgen05.alloc` not
  supported). No warp `kind::mxf4nvf4` / `mxf4` / `f8f6f4` in ANY family
  target's instruction table (fp4 round; re-confirmed against the CUDA 13.0
  CCCL headers this round: every `block_scale` spelling —
  `kind::mxf8f6f4.block_scale`, `kind::mxf4.block_scale`,
  `scale_vec::1X/2X` — exists ONLY in `tcgen05_mma.h`). So the REAL
  block-scaled-FP8 hardware path (DeepGEMM-class) is structurally absent
  on GB10; the only fp8 tensor instruction is the plain dtype-triple
  `m16n8k32.f32.e4m3.e4m3.f32` with scales applied outside the mma.
- GB10 FP8 roof, re-derived per the round brief (the CSV's 1979 TF is the
  H100 column): GB10 FP4 dense ~500 TF published ⇒ FP8 ~250 TF dense ⇒
  the mma issue rate measured in the fp4 round (~246 TF chained) IS the
  machine's fp8 ceiling. Memory roof 273 GB/s. The kernel needs
  33.6 MB of input per full pass over K — at 273 GB/s that is ~0.13 ms
  of pure traffic per K-sweep; the tensor path turns the problem from
  CUDA-core-FMA-bound (3.88 TF of 31 TF fp32 roof) into an L2/staging
  fight under a ~250 TF issue ceiling.

### Semantics gate FIRST — and it passes by construction

The problem's own operands ARE the mma's operands: `x_q`/`w_q` bytes are
E4M3 codes, and `m16n8k32.f32.e4m3.e4m3.f32` multiplies exactly those
codes with an f32 accumulator. The only question is the scale placement:
`scale × e4m3` is generally off-grid, so the per-128-block fp32 scales
cannot fold into the operands — each mma covers one 32-k slice of a
128-block, and the block scales multiply the mma's D result OUTSIDE the
instruction (`acc += (sx·sw)·d` per D cell). The 2026-12-01 T51
adjudication recorded a "GB10 QMMA write-back hazard" (stale accumulator
reads by FFMA consumers); this round re-derived the whole layout from
probes and found the hazard was a FRAGMENT-LAYOUT bug, not silicon.

### The layout re-derivation (the round's core finding)

Delta probes (single-byte sweeps + value-window attribution, the w8a8
methodology) on the OLD assumption — A pair-folded as
`row = (j&1)·8, k = t·8 + (j>>1)·4`, i.e. the f16-tile style — show a
WARP-UNIFORM D response: zeroing ANY byte in a row-half's k-window drops
the SAME two d-cells of EVERY lane, with no t-dependence at all. That is
exactly the "nondeterministic stale read" signature the T51 round chased
with barriers, smem round-trips and QMMA drains — but it is deterministic
mis-wiring: the hardware never sees most of the operand bytes, and the
cells that do light are the ones whose (row,k) the REAL layout maps to
that lane.

The REAL e4m3 layout (established by hypothesis sweeps and confirmed by a
full random-matrix exactness check, bad=0 vs a double reference over 256
warps × full 16×8 tiles):

- **A**: the row-fold and the k-half-fold are SEPARATE registers:
  `av = [(row, k=4t), (row+8, k=4t), (row, k=16+4t), (row+8, k=16+4t)]`
  — NOT the (row, k) pair-fold of every f16/IMMA tile in this repo.
- **B**: `bv = [(col g, k=4t), (col g, k=16+4t)]` (same quad shape).
- **D**: standard m16n8 map (d0/d1 = row g cols 2t/2t+1, d2/d3 = row g+8).

This is the SAME access pattern the round-18 w8a8 IMMA kernel uses — the
e4m3 mma shares the IMMA fragment geometry, and the round-18 w8a8 kernel
was the in-repo template that already had it right.

### Kernel design (shipped)

Tile 128×128, 8 warps (one 16-row band each), 16 n-fragments (64 f32
accumulator registers — same footprint as the house tf32/IMMA kernels),
TK=64 k-chunk per staging pass consumed as 2 k32 mma steps. Staging is
4B words along k (the only contiguous direction; K is a multiple of 128
per the spec, so the 4B fast path always fits — only the M/N edges
zero-pad). Scales hoisted per 128-block: TK=64 divides 128, so each pass
reads exactly one scale per row into smem; the scale index at the mma
loop follows the D CELL (`f·8 + 2t + (e&1)`), never the staging lane
(the fp4 round's probe-caught bug class). W11 Hilbert tile order for L2
reuse. Epilogue converts the f32 accumulator to fp16.

### Correctness ladder (all before the harness)

1. Fragment probes: single-byte sweeps → real layout; random-matrix probe
   (256 warps, full tiles) vs double reference: **bad=0, EXACT**.
2. Kernel-shaped mini-GEMM (128×128×256, real staging + scales) vs a
   block-accumulating double reference with the problem's exact semantics:
   **bad=0**.
3. Edge shapes with the kernel's own bounds (M/N not multiples of 128,
   K∈{128,256,384,512}): 5+4 cases, **all bad=0** (zero-padding carries
   the edges; the 1×1 and small shapes never reach the tensor path —
   dispatch gates M≥128 && N≥128 and keeps the exact regblock for
   everything else).
4. `harness/test.sh` (the CUDA bar): **PASS** — statement example, small
   random, odd-mn, 1×1, perf shape (all five, with the perf shape running
   the tensor path).
5. `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all compile (the
   tensor path is sm_121-only by the `__CUDA_ARCH__ == 1210` guard;
   sm_90/sm_100 keep the regblock).

### Variant ladder (perf shape M=2048 N=4096 K=4096, probe rig, best of 5)

| variant | time | note |
|---|---|---|
| shipped fp32-LUT regblock (fresh) | 8.86 ms | 3.88 TF |
| v1: e4m3 mma, TK=32, strip order | 3.07 ms | 11.2 TF |
| v2: TK=64 (2 mma steps/pass) | 2.92 ms | 11.8 TF — the extra 8 KB smem wins |
| v3: v2 + W11 Hilbert tile order | 2.39 ms | 14.4 TF |

Official bench (harness/perf.sh, flock, 3 runs): **2.297 / 2.264 / 2.259
ms — 8.86 -> 2.26 ms best-of-5 (-74.5%, 3.92x), 15.2 TFLOPS** on the
34.4-GFLOP problem statement (mma-side rate far higher; the kernel is
staging/L2-bound, as the roofline predicts for GB10).

### Result

SHIPPED. The T51 "QMMA write-back hazard" adjudication is RETIRED —
replaced by the probed e4m3 fragment layout and this kernel. Remaining
gap: staging-bound at 15.2 TF vs the ~250 TF issue ceiling;
cp.async-style pipelining lost in the w8a8 measurements (occupancy
mechanism) and TK=128 single-stage lost here by the same 1-block/SM
mechanism, so the documented next step is multi-stage pipelining within
the 2-block/SM residency envelope, not bigger tiles.
