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
