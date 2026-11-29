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
