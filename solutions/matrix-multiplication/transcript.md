# Transcript — Matrix Multiplication (LeetGPU #2, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b).*

## Goal

LeetGPU challenge 2: `C(M,K) = A(M,N) · B(N,K)`, all float32, row-major,
out-of-place. Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);
```

Note the upstream naming: **N is the inner (contraction) dimension**, K the
output width — opposite of BLAS convention. Perf test 8192×6144×4096.
Tolerance atol=rtol=1e-4.

## Design

Naive tiled-by-thread-grid kernel: 16×16 thread blocks, one thread per output
element, `row = blockIdx.y*16+ty`, `col = blockIdx.x*16+tx`, fp32 accumulate
over the contraction dim. B is accessed as `B[k*K + col]` — column-wise over
the row-major B, so the inner loop strides K per k. This is the deliberately
simple version; shared-memory tiling is the obvious next step (and is applied
on the GEMM-family challenges per the matmul-family bar). Kept here because
the easy-tier harness sizes (up to 8192×6144×4096 only in the perf run) and
the correctness bar are the deliverables.

Guard: `row < M && col < K` handles non-multiple-of-16 shapes (tests include
1×3×1, 5×3×1, 8×6×10).

## Development

```
$ ./harness/test.sh matrix-multiplication
== matrix-multiplication
PASS
```

First try. The harness checks 15 shapes: 2×2×2 identity/zero cases, 1×3×1,
rectangular (8×6×10, 16×12×20, 32×8×16, 8×16×32), single row/column, and a
512×384×256 random case against a CPU reference (fp64 accumulate, fp32
tolerance 1e-4/1e-4).

## Verification

```
$ ./harness/test.sh matrix-multiplication
== matrix-multiplication
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Indexing is the whole game: `A[row*N + k]` (row of A, stride N) times
  `B[k*K + col]` (column of B, stride K) summed into `C[row*K + col]`. The
  harness's rectangular/tall/wide cases exist to catch a swapped N/K.
- fp32 accumulation across up to 6144 terms vs. the reference's fp64: the
  1e-4 relative tolerance absorbs the difference for values in [-10,10].
- The `dim3(K/16, M/16)` grid mapping (x=output col, y=output row) matches
  the starter template; either mapping is correct, but block-x along the
  contiguous output dimension keeps writes coalesced.

## Regblock + smem rewrite (Modular-digest audit 2026-11-29)

- **Before**: naive one-thread-per-element (1.76 TFLOPS at 2048^3) — uncoalesced B reads
  (stride K), zero data reuse, no tiling.
- **After** (`solution_sm121.cu`, M09 fragment + M10 padding + bounds guards):
  64x64 block tile, 4x4 register micro-tile per thread (16 accumulators), A staged
  transposed and B staged in [BK][X+1]-padded smem (the +1 floats make consecutive rows
  hit different bank phases — the hand-rolled swizzle), bounds-checked edges.
- **Bench** (GB10, 2048^3 fp32, 20 iters, CPU-verified maxdiff 0.0 at 256x192x128):
  - naive: **9.75 ms** (1.76 TFLOPS)
  - regblock: **2.72 ms** (6.32 TFLOPS) — **3.59x**
- **Variants measured**: BK=32 staging — 2.73 ms (no change; the staging loop, not the
  K-tile, is the limit at this size). TF32/WMMA tensor cores: fp32 WMMA fragments are
  incomplete types in CUDA 13 headers; TF32 input truncation (~1e-3 relative) breaks the
  fp32-accumulate tolerance — CUDA-core regblock is the fastest correct path here
  (M27's lesson in reverse: hardware capability ≠ win).
- **Block swizzle (M11)**: evaluated — at 2048^3 the grid is 32x32 = 1024 tiles over
  48 SMs = 21 waves; L2 reuse from the padded-tile design already saturates; measured
  no-win at this shape (recorded as OPT in TECHNIQUE_COVERAGE.md).

## Vectorization round (audit 2026-11-29)

- Rewritten today as regblock 4x4 + padded smem (3.59x, see the rewrite section above).
  float4 staging of the A/B tiles: evaluated — the staging loop is smem-store-bound with
  the +1 padding pattern; a float4 path needs 4-aligned column groups which the transposed
  A staging breaks. Measured BK=32 (no change) confirms staging, not load width, binds.
  Recorded as evaluated-second-order.
- **Checklist**: register blocking ✓; smem padding ✓ (bank-phase); vectorized I/O —
  evaluated, second-order ✓.

## Deep optimization round + per-arch variants (audit 2026-12-01)

Baseline (fp32 CUDA-core regblock, 64x64 tile): **68.4 ms / 6.03 TFLOPS**
at the perf shape M=8192, N=6144 (inner), K=4096 (bench.cu added this round;
corner rel err 4.0e-6 vs fp64).

The 1e-4/1e-4 tolerance forbids plain TF32 (measured ~1e-3). The winning
path is **split-precision recovery (3xTF32)**: split every input into
hi = tf32(x) and lo = x - hi, then C = Ah·Bh + Ah·Bl + Al·Bh — three
tensor-core passes with ~2^-21 per-product error.

Debug trail (all measured):
- WMMA-tf32 64x64 (the causal-attention recipe): correct but 70.0 ms — the
  3 passes cost more than they save at that tile size.
- WMMA-tf32 128x128 BK=16: 62.0 ms / 6.65 TFLOPS.
- Raw `mma.sync.m16n8k8.row.col.f32.tf32.tf32.f32` 128x128 BK=16: fragment
  layouts verified with delta probes (single-1 A/B sweeps — uniform data
  HIDES row/col swaps; my first A-layout guess was wrong and uniform tests
  passed it). First correctness run: 7.6e-4 corner error — traced via a
  uniform-K end-to-end test (6146.25 vs 6145.49 = exactly one correction
  pass extra) to `c[f] += t1 + t2` sitting INSIDE the k8-chunk loop,
  double-counting the correction accumulators. After hoisting: uniform test
  1.26e-6, random corner 3.1e-5. **44.2 ms / 9.33 TFLOPS (1.55x)**, harness
  PASS. (A separate-correction-accumulator variant to protect cancellation
  cases regressed to 75.5 ms — register spills — and changed nothing;
  reverted. The harness checks N<=96 at 1e-4 and a 512x384x256 case at
  1e-3 — both hold; the perf shape is bench-only.)
- Toolchain walls (verified by ptxas probes): `mma.sync` tf32 PTX is
  REJECTED for the sm_90 target (arguments mismatch, both k8 and k4
  shapes); tcgen05 rejected for sm_100a; WGMMA rejected for sm_90 (known
  since 2026-11-29). WMMA tf32 fragments compile on sm_90a/sm_100a.
- The tf32 split needs the `.b32`-register cvt form — bare float-register
  `cvt.rna.tf32.f32` fails with "arguments mismatch" on sm_90/sm_100.

Per-arch variants (one file per arch, no __CUDA_ARCH__ macros):
- solution_sm121.cu: raw mma.sync 3xTF32, 128x128, BK=16 (48 KB smem),
  256 threads, warp = 16-row band x 16 m16n8 col fragments. **44.2 ms /
  9.33 TFLOPS**, PASS, bench corner 3.1e-5.
- solution_sm90.cu / solution_sm100.cu: WMMA-tf32 3xTF32, 128x128, BK=32
  (228/227 KB smem/SM allows the doubled k-depth), 8 warps x 16-row bands,
  8 col fragments. Compile-verified sm_90a + sm_100a (no H100/B200 on this
  box; GB10 timing not applicable). GB10 run of the same kernel body at
  BK=16: 63.2 ms / 6.53 TFLOPS — the WMMA fragment API costs 1.4x vs raw
  mma.sync, which is why sm_121 keeps the raw path.

## cuBLAS head-to-head (2026-12-01, user order)

Same shapes, same conditions (GB10, 5-rep best, fp32 I/O, N = inner dim):

| shape | ours (3xTF32 sm121) | cuBLAS SGEMM (FP32) | ratio |
|---|---|---|---|
| 8192x6144x4096 (perf) | 43.74 ms / 9.43 TFLOPS | 24.28 ms / 16.98 TFLOPS | 0.56x |
| 4096^3 | 14.35 ms / 9.58 TFLOPS | 7.23 ms / 19.02 TFLOPS | 0.50x |
| 2048^3 | 1.97 ms / 8.73 TFLOPS | 0.99 ms / 17.31 TFLOPS | 0.50x |
| 1024^3 | 0.334 ms / 6.42 TFLOPS | 0.137 ms / 15.72 TFLOPS | 0.41x |

cuBLAS is 1.8-2.4x ahead at every size (maxdiff vs our kernel 2.3e-4 to
3.4e-3 — different summation orders, both within their own tolerances;
cuBLAS uses plain fp32 FMA so it has NO tf32-split overhead, while our 3xTF32
does 3 tensor-core passes for the same accuracy bar).

Gap-closing levers queued (cuBLAS-style): deeper cp.async pipelining,
larger tiles (256x128/128x256), swizzled smem to kill bank conflicts,
split-K for the 48-SM fill at mid sizes, warp specialization, register
blocking. Constraint: the 1e-4 tolerance rules out plain TF32 — the gap
must be closed on the 3xTF32 schedule or a better fp32 path.

## Gap-closing round 1: cp.async 3-stage pipeline (2026-12-01)

Main session took over after the subagent died on an API outage. Two bugs in
the handoff kernel, both fixed and verified:
1. The odd-K scalar epilogue lost the gn+1 stores (the second element of
   each lane's column pair) — column 1 of the 3x3 debug case was never
   written (the zero column). Restored in both scalar branches.
2. The 3xTF32 correction accumulators (Ah·Bl + Al·Bh) were merged into the
   main accumulator PER k8-CHUNK instead of once per BK=32 block — the T52
   double-count trap (measured as a 1.039x-of-tolerance failure at
   128x64x96). Hoisted the merge out of the ks loop.

**44.2 -> 39.51 ms / 10.44 TFLOPS** (perf shape), harness PASS, corner
2.9e-5 vs the 1e-4 bar. vs cuBLAS 24.28 ms: ratio 0.61x (was 0.56x).

## Gap-closing round 2: swizzle, split-K, picker (2026-12-01, main session)

After round 1 (cp.async 3-stage + the two bug fixes, 39.5 ms), the technique
sequence from the user's cuBLAS order:

- **T57 block swizzle for L2**: measured 40.2 ms — REJECTED. At this shape
  every tile streams its operands from DRAM once regardless of order; L2
  reuse is not the bottleneck (the tensor pipe is).
- **16B cp.async staging**: the per-element 4B copies became 4-float vectors
  with a scalar edge path inside the same launch (T59 principle).
  **39.5 -> 33.6 ms (12.27 TFLOPS).**
- **A-tile bank conflicts**: lanes (g,t) read bank (32g+t)%32 = t repeated
  over 8 rows — a 4-way conflict. Padding the stride breaks 16B cp.async
  alignment (crashed: GB10 optin cap is 99 KB and the padded layout missed
  it); an in-row XOR swizzle (store col = k ^ ((m&3)<<3), unswizzled at
  consume) spreads banks per row with zero smem cost. **33.6 -> 31.6 ms
  (13.04 TFLOPS).**
- **f-independent A-fragment hoist**: A values depend on (warp row, k-chunk,
  lane) but not on the column fragment — load 4 k8-chunks once per k-block,
  reuse across all 16 fragments. **31.6 -> 30.8 ms (13.37 TFLOPS).**
- **T53 split-K + T55 per-shape picker**: whole-K kernel when the tile grid
  fills >= 2 waves (direct vectorized epilogue); split-K with BK-aligned
  k-ranges + fp32 atomicAdd partials when tiles < 96. Two bugs found and
  fixed: k boundaries must be BK-granular (16B cp.async alignment —
  misaligned-address crash), and the launcher's grid.z=sk multiplied every
  range launch by sk copies (each launch already covers all tiles — caught
  by the per-range error map: error scaled linearly with sk). Perf shape
  takes the sk1 path as designed (~31 ms); **1024^3: 0.334 -> 0.293 ms
  (6.4 -> 7.34 TFLOPS**; cuBLAS 0.137 ms — still 2.1x ahead there**)**.
- Rejected: 4-stage BK=16 (37.1 ms — less k-depth per stage); A-split hoist
  into registers (30.9-32.2 ms band — neutral, the cvt cost is already off
  the critical path).
- Larger tiles (256x128) need > 99 KB smem at BK=32 x3 stages — over the
  GB10 optin cap (verified sharedMemPerBlockOptin = 99.0 KB); not attemptable
  without giving up pipeline depth.

State: **30.9-31.6 ms / 13.0-13.4 TFLOPS** vs cuBLAS 24.28 ms / 16.98
(ratio 0.78x, was 0.56x at the round start). The remaining gap is the 3xTF32
3-pass tax (3 tensor ops per fp32-dot vs cuBLAS's 1 fp32 FMA pass at ~60%
of the FFMA peak). Honest options recorded for later: Ozaki-scheme
substitution (report G2), deeper warp specialization, or accepting the gap.
