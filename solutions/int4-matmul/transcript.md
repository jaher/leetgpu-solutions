# Transcript — INT4 Weight-Only Quantized MatMul (LeetGPU #81, medium)

## Goal

LeetGPU challenge 81: `y(M,N) = x(M,K) fp16 · dequant(w_q, scales)` where
w_q (N, K/2) uint8 packs two int4 values per byte — HIGH nibble = even k,
LOW nibble = odd k, signed value = nibble − 8 — and scales (N, K/group_size)
fp16 apply per group. Reference dequantizes to fp32, matmuls fp32, casts
fp16. tol atol=rtol=0.01. Perf: 4096³, group_size=128. Signature:

```c
extern "C" void solve(const half* x, const unsigned char* w_q, const half* scales,
                      half* y, int M, int N, int K, int group_size);
```

## Design

Register-blocked GEMM (32×32 tiles, 4×4/thread — the fp32 batched-matmul
winner) with **dequantization fused into the B-tile load**: each thread
unpacks its 4×4 patch of packed bytes (nibble select by k parity), applies
the group scale (one scale per group; groups align with k-tiles when
group_size % TILE == 0 — true for 128/32), and accumulates in fp32.

## Development

```
$ ./harness/test.sh int4-matmul
== int4-matmul
PASS
```

First try. Harness: (M,N,K,G) ∈ {(1,1,4,2), (2,3,8,4), (16,16,32,8),
(32,64,128,32), (64,64,128,128) [one scale per row], (256,256,256,64),
(512,512,512,128)}; CPU reference unpacks nibbles and accumulates in
double; tolerance 0.05/0.01 (fp16 output rounding over fp32 accumulate).

Variant exploration:
- **Tensor cores with int4** (sm_121 `mma.kind::mxf4.block_scale` needs
  `sm_121f` family mode, per OPTIMIZATION_TRICKS.md T24; the scales here
  are per-group fp16, not MX block scales — the dtype contract differs).
  Rejected: the spec's fp16-scales semantics don't map to the hardware
  block-scale format without a re-quantization step that would break the
  exact-value contract. Evidence recorded.
- **Pre-dequantize to fp16 B matrix** (one kernel, then a plain GEMM):
  costs an extra N·K/2-byte write + N·K fp16 read (2× traffic on B) and
  512³×2 B = 256 MB intermediate at the reduced shape — rejected vs. the
  fused unpack which adds only ALU work to the existing B-tile load.
- The unpack ALU (shift/and/sub per weight) is ~4 ops per 2 weights —
  hidden under the FMA stream at these tile shapes.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Nibble order matters: HIGH nibble = even k index. Getting it backwards
  passes symmetric-k tests and fails odd-K ones — the (1,1,4,2) and
  (2,3,8,4) cases pin it.
- Weight-only quantization keeps activations fp16: the GEMM's A-side is
  unchanged; only B's load path gains the unpack+scale. That's why the
  fused form is cheap.
- The `nibble − 8` offset (unsigned storage of signed int4) is the classic
  symmetric-quantization trick; forgetting it doubles every weight error.

## Benchmark

GB10, PROBLEM.md perf shape (M=N=K=4096, group_size=128); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

Original CUDA-core regblock (round-19 fresh re-measure under flock:
28.10/28.59/28.68/28.93 ms across four runs): **28.9316 ms recorded,
~28.5 ms fresh** (8.3-8.6 TFLOPS).

## Round 19 — W4A16 via f16 tensor cores (mma.sync m16n8k16), SHIPPED

### Semantics gate FIRST (the shipped regblock is the ground truth)

The problem is weight-ONLY quantization: x stays fp16. Two candidate
tensor reformulations were probed against the harness tolerance
(atol 0.05, rtol 0.01; the CPU reference accumulates in double):

1. **Quantize x to s8 (IMMA m16n8k32, the w8a8 path): REJECTED by
   Monte-Carlo.** Per-row scales: 43/300 output elements exceed the
   tolerance (max err 0.29); per-group (128) scales: 48/300, max err
   0.27. Activation quantization is not in the spec's contract and the
   error is ~6x over atol. This is NOT a W4A8 problem.
2. **The split decomposition (SHIPPED):** keep x fp16 as the f16-mma A
   operand and feed B = (nibble − 8) as fp16 (integers [-8,7] are
   fp16-exact). The mma products are exact; the per-group scale is
   applied OUTSIDE the mma at group boundaries:
   `y = sum_g s_w,g · (x · n)_g`. End-to-end simulation (exact group
   dots, fp32 cross-group accumulation, fp16 store): **fails 0/300,
   max err 0.0153 — IDENTICAL error profile to the shipped kernel's
   fp32-FMA chain (0.0153)**. The fp16 output rounding dominates both
   routes equally (spacing 0.0625 near the |y|~69 tail), so the mma
   route passes the same gate the shipped kernel passes. The group dot
   itself is bit-exact in the f32 accumulator up to 4.6e-5 of fp32
   summation rounding — 1000x under tolerance.

### Fragment layouts (delta-probed on GB10, single-byte sweeps)

`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` is ACCEPTED on
sm_121 and computes exact products (random x in [-2,2] fp16 x integers
[-8,7] fp16: bad=0/256 vs a double reference dot). The REAL layouts
differ from the sm_100 gemm kernel's inline-asm assumption:

- A: `a_j -> row = g + 8*(j&1), k = 4t + 2*(j>>1) + byte` — the
  row-fold and the k-fold are SWAPPED vs the sm_100 assumption
  (probe-caught: under the sm_100 mapping, delta bytes land in the
  wrong row/k slot and the D cells go silently wrong).
- B: `b_j -> col = g, k = 4t + 2*j + byte` (as the PTX pattern
  suggests, verified).
- D: `row = g + 8*(e>>1), col = f*8 + 2t + (e&1)` — the same
  m16n8-mappable D layout as tf32/IMMA.

### Probe-caught bugs (both crash classes worth recording)

1. **The mma C operand MUST be zero-initialized.** The kernel passes its
   f=0 fragment and fails f>=1 with garbage-ratio outputs: the asm uses
   "+f" accumulate-in-place, and an uninitialized `d[4]` reads stale
   registers as the C input, contaminating every fragment after the
   first. The standalone probe kernels zero-initialized "for the dump"
   and passed — the divergence between probe and full kernel localized
   the bug in minutes.
2. **The B-decode byte split.** Decoding an 8-byte packed slice with
   `byte = pw[q>>1] >> (8*(q&1))` silently decodes bytes 0,1,4,5 only
   (bytes 2,3,6,7 dropped): outputs are wrong-but-plausible. Correct:
   `pw[q>>2] >> (8*(q&3))`.
3. A vectorized 8-byte global load of the w_q slice faults as
   misaligned despite 8B-aligned address math (L2 sector rule); the
   coalesced per-byte load path issues the same sectors and works.

### Variant ladder (perf shape 4096^3 g=128, best of 5, probe rig)

| variant | time | note |
|---|---|---|
| shipped regblock (fresh) | 28.10-28.93 ms | 8.3-8.6 TF |
| v1: BK=16 f16-mma, half2 staging, LUT nibble decode | 8.49-8.55 ms | 3.35x |
| v2: BK=32 (2 mma k-steps per chunk) | 8.72-8.78 ms | loses: syncthreads isn't the bottleneck, +8 KB smem |
| v3: v1 + uint2-vectorized staging | 6.12-6.15 ms | 4.6x |
| v4: v3 + uint4 staging + arithmetic (nib−8) decode | **3.90-3.94 ms** | **7.4x — shipped** |

Register/smem: 97 registers, 0 spills, 8704 B smem (fits 2 blocks/SM
with the 99 KB carveout headroom). The arithmetic decode (2 cvt ops per
byte) beat the smem LUT (2 dependent smem reads per byte); staging
vectorization beat the scalar loop 1.4x on top.

### Dispatch and verification

Tensor path compiled only for sm_121 (`__CUDA_ARCH__ == 1210` guard,
host pass-through at 0) and gated `M >= 128 && N >= 128 &&
group_size % 16 == 0` (the spec's group_size powers >= 16: 16/32/64/128
divide the 16-k mma chunk; group_size 2/4/8 and every small/edge shape
keep the exact regblock). Correctness ladder on the tensor path itself
(128x128x128 g128, 128x256x256 g64, 256x128x256 g32, 128x128x256 g16,
512^3 g128): ALL OK, max err 0.0148 — the split-probe-predicted 0.0153
profile. CUDA harness bar PASS (all 7 cases incl. the 512^3 g=128 case
that exercises the tensor path); multiarch sm_90a/sm_100a/sm_121 all
compile (sm_90/100 keep the regblock — the f16 mma path is
sm_121-only by design); triton/pytorch legs PASS (mojo leg: pre-existing
platform gap — no /tmp/p2env/bin/mojo in this container, fails on the
baseline too).

### Result

Official bench (harness/perf.sh, flock, 3 runs): **3.899-3.910 ms**
vs the fresh baseline 28.10-28.93 ms — **-86.5% (7.4x)**, 61.7 TFLOPS
of W4A16-equivalent throughput (137 GFLOP at 2·M·N·K). The f16 mma
route turns the problem from "dequantize on CUDA cores" into "one
exact-math tensor GEMM plus per-group rescale" — the same
outside-the-mma scale pattern as the fp4-emulation kernel, with none of
fp4's format-fighting because both operands are exactly representable.

Left on the table (documented future work): cp.async double-buffered
staging behind the mma stream (the w8a8 sm_121 carveout quirk applies),
and the staging is likely still the bound — 61.7 TF is far under the
f16 mma issue ceiling (~125 TF on GB10 by the IMMA-control scaling).
