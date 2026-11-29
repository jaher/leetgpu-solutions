# int8-quantized-matmul — transcript

## Goal

LeetGPU #32 (medium). Full asymmetric quantized GEMM: A (M,K) int8 × B (K,N)
int8 with per-tensor scales (sA, sB, sC) and zero-points (zA, zB, zC):
`C = clamp(rint((A−zA)(B−zB)·sA·sB/sC) + zC, −128, 127)`. The statement
explicitly mandates round-half-to-even (`rintf`) and calls out that
`roundf`/`floorf(x+0.5)` differ on ties. Accumulation must be int32-exact.
Perf shape M=8192, N=4096, K=2048 — 68.7 G MACs (137 GFLOP int8).

## Design

The zero-point subtraction is the interesting constraint. `(A−zA)` spans
[−255, 255] — it does NOT fit int8 — so staging shifted values into the
dp4a path would wrap and break exactness. Two options:

1. widen smem tiles to int16 and lose dp4a (scalar IMAD path), or
2. keep raw int8 dp4a for S = Σ a·b and apply the zero-point correction
   algebraically in the epilogue:
   `Σ(a−zA)(b−zB) = S − zB·SA[i] − zA·SB[j] + K·zA·zB`
   where SA[i] = Σₖ a[i][k] (row sums) and SB[j] = Σₖ b[k][j] (column sums),
   both int32-exact and computed by two cheap pre-pass kernels (one block per
   row/column, shuffle-reduced).

Option 2 keeps the full dp4a data path; the pre-passes read A and B once
each (48 MB at perf shape, ~0.2 ms) against a 13.9 ms GEMM. The epilogue is
purely int32 until one fp32 multiply by `(sA·sB/sC)` — the product of three
fp32 scales folded at compile time of the call — then `rintf` (half-to-even),
`+zC`, clamp, store int8.

Correction-exactness: S ≤ 127·127·K fits int32 for K ≤ 2.3e12; SA ≤ 127·K;
the correction terms are int32 arithmetic on values ≤ 2³¹ — exact by
construction, and the reference verifies with int64.

## Development with failures

1. **The int8 zero-point fold trap (caught on paper, not on hardware).** The
   first instinct — subtract zA during staging and store int8 — wraps for
   a − zA < −128 or > 127 (e.g. a = 127, zA = −128 → 255). The solution
   header documents the false start; the algebraic identity was the fix.
   This is a classic asymmetric-quantization bug that torch/q-dnn kernels
   avoid the same way (zero-point folding into precomputed row/col sums —
   the "sum" term of the expanded product).
2. **Reference cost at perf shape.** The int64 direct dot-product reference
   is O(M·N·K) = 68.7 G — minutes on CPU. The spec samples 2048 cells
   (64 rows × 32 cols strided) and uses the same SA/SB identity form; full
   int64 verification runs on the smaller cases (odd dims with nonzero
   zero-points, moderate).
3. **Tie behavior verified directly**: a crafted case A=[1,0], B=[5,0],
   sC=2 → scaled exactly 2.5 → must rint to 2 (half-to-even), not 3.
   `roundf` would give 3; `rintf` gives 2 — the harness case fails if the
   kernel used the wrong rounding.

## Verification

- `harness/specs/int8-quantized-matmul.cu`: statement examples 1 and 2
  (nonzero zero-points), half-to-even tie case, clamp case (127·127·4 with
  sC=0.001 saturates to 127; −128·127·4 saturates to −128), random odd dims
  with nonzero zero-points (int64-exact reference, ±1 boundary allowance for
  fp32 .5-edge flips), moderate, perf shape (2048 sampled cells) — all PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=8192, N=4096, K=2048, best of 5:

| variant | time | throughput |
|---|---|---|
| rowsum/colsum pre-passes + dp4a regblock | **13.88 ms** | 9.91 TFLOPS int8 |

Same regblock family as #149 (23.32 ms at 137 GFLOP there vs 13.88 ms at
137 GFLOP here — #149's perf shape was 4096³ with a quantize pass on the A
side; this problem's M=8192 gives 2× the parallelism and no quantize pass,
landing at 9.9 TFLOPS, the best int8/dp4a figure in the repo). The GEMM
reads A once (16 MB), B once (8 MB), writes C (32 MB) plus L2-resident tile
traffic; ~4.0 GB moved in 13.9 ms ≈ 290 GB/s effective — above the 232 GB/s
DRAM streaming peak, so smem tile reuse is doing real work.

## Teaching pass

- **Zero-points don't fold into int8.** `(a − zA)` needs 9 bits. Any kernel
  that pre-subtracts zero-points into an int8 buffer is wrong for extreme
  values; the fix that preserves dp4a is the algebraic expansion with
  precomputed row/col sums — which also matches how production kernels
  (QGEMM with per-tensor affine) structure it.
- **Half-to-even is a one-instruction difference with a one-bit blast
  radius.** A tie at exactly .5 happens whenever sC is a power of two (very
  common in real quantization graphs). The harness tie case is worth its
  weight: it's the only test that distinguishes `rintf` from `roundf`.
- **The ±1 output allowance on the reference is about fp32, not int math.**
  The int32 chain is exact; the single fp32 scale multiply can straddle a
  .5 boundary differently than a higher-precision reference, flipping one
  quantization level — same class of allowance as #149's boundary flips.
- **dp4a at 9.9 TFLOPS on GB10** — 68% higher than #149's figure, purely
  from M=8192 occupancy (256×64 blocks) and no quantize prologue. int8
  CUDA-core GEMM on this part is launch-shape sensitive; measure before
  assuming a fixed throughput number.
