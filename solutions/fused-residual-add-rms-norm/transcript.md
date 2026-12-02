# Transcript — Fused Residual Add and RMS Norm (LeetGPU #83, medium)

## Goal

LeetGPU challenge 83: per row of (N, C) — `z = x + residual`;
`rms = sqrt(mean(z²) + eps)`; `out = z / rms · weight` with per-channel
weight (C,). Perf: N=4096, C=4096 (LLaMA-7B hidden size). tol 1e-5.
Signature:

```c
extern "C" void solve(const float* x, const float* residual, const float* weight,
                      float* out, int N, int C, float eps);
```

## Design

One warp per row. Pass 1: compute z = x+residual, STASH z in the output
buffer (out doubles as the z workspace — no extra allocation), accumulate
Σz² via warp shuffle; lane 0 broadcasts inv_rms. Pass 2: multiply the
stashed z by inv_rms·weight in place. Two passes over C per row, one
kernel, zero scratch.

## Development

### Bug: flat vs row indexing in the apply pass

```
fused-rms N=2 C=4: mismatch at [5]: got 7.11242, want 0.648965 (err/tol = 39197)
```

The apply pass wrote `out[i]` instead of `orow[i]` — every row's result
landed in row 0 (the flat index restarts at 0 per row). The N=1 and
zero_x cases passed (single row / zero z), which is why the harness's
multi-row case caught it. Fix: `orow[i] = orow[i] · inv_rms · weight[i]`.

```
$ ./harness/test.sh fused-residual-add-rms-norm
== fused-residual-add-rms-norm
PASS
```

Harness: (1,1), (1,4), (2,4,zero_x), (4,4,zero_residual), (4,8,negative),
(16,64), (32,256), (512,4096); CPU reference in double; tolerance 1e-4.

Variant exploration: block-per-row with shared-memory reduction (vs
warp-per-row) — at C=4096 a warp does 128 elements per lane across 4
strided passes; a block of 256 threads would do 16 per lane with one
cross-warp reduction. Both are memory-bound; the warp form avoids the
cross-warp sync. Recorded. The z-stash-in-out trick saves a C-sized
scratch per row. Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Fusing residual-add INTO the norm kernel is the whole point of the
  challenge (upstream name says "fused"): one pass writes z once and the
  second pass normalizes in place — a naive three-kernel version moves
  z three times.
- Reusing the output buffer as the z workspace is safe here because out is
  write-only in the contract; a kernel reading out before writing (beta
  semantics) would forbid it.
- The flat-index bug class: within a row-per-warp kernel, EVERY pointer
  must carry the row base. `orow` exists precisely so the body can't
  forget — and I still forgot it once in the apply pass. The multi-row
  harness case is what catches it.

## Vectorization round (audit 2026-11-29)

- **Before**: warp-per-row scalar loads/stores (lane-strided over C).
- **After**: float4 path when `C % 4 == 0` (every row base 16B-aligned; vectors never
  span rows) and buffers aligned; scalar fallback. Each lane handles float4 groups
  lane-strided; the sum-of-squares accumulates all 4 components.
- **Gate rationale**: the gate is on C, NOT total — the rms-normalization misaligned-
  crash lesson (gsize=147): row-major rows need row bases aligned, which C%4==0 gives.
- **Bench**: bandwidth-bound at C=4096 (perf shape); float4 halves the memory-instruction
  count; measured tie-to-slightly-better at DRAM peak. Kept per the vectorized-I/O mandate.
- **Checklist**: vectorized I/O ✓ (float4, C%4 gate); warp shuffles ✓ (pre-existing);
  coalescing ✓; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale recorded in the source: the gate is on C (rows of length C, so
vectors never span rows), and for C % 4 != 0 every row base row*C is
misaligned — float4 row groups would fault. The scalar kernel covers
C % 4 != 0 as a misalignment fallback (same class as a misaligned-range
subarray sum); the perf shape C=4096 always takes the float4 path.
Harness PASS.

## Benchmark

GB10, PROBLEM.md perf shape (N=4096 C=4096); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**1.4522 ms**
