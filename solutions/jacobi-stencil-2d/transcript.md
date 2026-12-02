# Transcript — 2D Jacobi Stencil (LeetGPU #69, medium)

## Goal

LeetGPU challenge 69: one iteration of the 5-point stencil:

```
out[i,j] = 0.25·(in[i−1,j] + in[i+1,j] + in[i,j−1] + in[i,j+1])   (interior)
out = in                                                           (boundary)
```

Perf: 8192×8192 fp32. tol 1e-5. Signature:

```c
extern "C" void solve(const float* input, float* output, int rows, int cols);
```

## Design

One thread per cell, 16×16 blocks, `const __restrict__` + `__ldg` on the
four neighbor loads (T40: read-only path; the compiler infers it, but the
explicit `__ldg` documents intent and pins the non-coherent cache behavior
for the row-±1 loads). Boundary cells copy through unchanged — the guard
is `r==0 || r==rows-1 || c==0 || c==cols-1`.

## Development

```
$ ./harness/test.sh jacobi-stencil-2d
== jacobi-stencil-2d
PASS
```

First try. Harness shapes: 1×1 (everything is boundary), 2×2, 3×3, 5×7,
16×16, 64×48, 257×129 (ragged), and the 8192² perf shape; CPU reference
applies the same rules; tolerance 1e-5.

Variant exploration: shared-memory tile staging — the halo is 2 rows/cols
per 16×16 tile (18×18 loads vs 256 unique); the four neighbor reads hit L1
heavily already and the kernel is pure streaming at 8192² (1 GB r/w).
Recorded as considered-not-taken with that arithmetic. The "one Jacobi
iteration" contract means no convergence loop — a `while (diff > eps)`
would loop forever on the perf input. Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Stencil kernels are the canonical halo-exchange pattern; for a SINGLE
  iteration with no convergence loop the L2/L1 does the halo job — shared
  memory tiling pays when the same tile is swept many times (multi-
  iteration fusion).
- The boundary guard covers four edges in one condition; the 1×1 and 2×2
  cases make every cell boundary and pin down the copy path.

## Benchmark

GB10, PROBLEM.md perf shape (8192x8192); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**2.7509 ms**
