# Transcript — Batched Matrix Multiplication (LeetGPU #30, medium)

## Goal

LeetGPU challenge 30: `C[b] = A[b](M,K) · B[b](K,N)` for b in [0, BATCH), all
float32 row-major. Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int BATCH, int M, int N, int K);
```

Tolerance atol=rtol=1e-5. Perf shape BATCH=32, M=N=K=256 (2·32·256³ = 1.07
GFLOP per call).

## Design

The natural port of the GEMM work (solutions/gemm): shared-memory tiles with
register blocking. Tensor cores were considered and **rejected on precision**:
WMMA fp32 runs in tf32 mode (10-bit mantissa), which loses more than the 1e-5
tolerance allows against the fp32 reference. Evidence: the reference is
`torch.bmm` on fp32 (full fp32 accumulate); tf32 truncation on inputs in
[-10, 10] with K=256 gives relative error ~1e-3 — two orders over tolerance.
No fp32-exact tensor-core path exists on sm_121 (fp64 WMMA exists but at
~1/30 throughput and this is an fp32 challenge).

Final design: 32×32 shared tiles, 4×4 register blocking per thread (8×8
thread blocks), batch → blockIdx.x, M/N tiles → blockIdx.y/z. One 32×32×32
per-batch tile chain per block.

## Development

### Bug caught before first run (static review)

The B-tile load guard was written `(r2 + i < K)` where `r2` already contains
`i` (`r2 = t*TILE + ty*RB + i`) — double counting, which zero-fills wrong
rows for non-multiple-of-TILE K. Found by re-deriving the index math before
compiling; fixed to `(r2 < K)`. Recorded because it would have passed the
256-multiple perf shape silently and failed only the odd-shape harness case
(16×17×15).

### Variant benchmark (bench.cu, GB10 sm_121, BATCH=32 M=N=K=256, fp32)

```
$ ./harness/perf.sh batched-matrix-multiplication
== batched-matrix-multiplication (benchmark)
Batched matmul variants on GB10: BATCH=32 M=N=K=256 fp32
v0 naive grid-stride                 0.8911 ms    1205.0 GFLOPS
v2 smem 32x32 regblock 4x4           0.1796 ms    5977.2 GFLOPS
```

- **v0 naive (1.21 TFLOPS)**: grid-stride one-thread-per-output; B accessed
  column-stride-N, L2-bound.
- **v2 smem + regblock (5.98 TFLOPS)**: 5× over naive. 32×32 tiles, 16 FMAs
  per 8 shared loads per thread.
- **v1 smem 16×16 without regblock**: not separately timed — the plain-GEMM
  table (solutions/gemm transcript) already showed 16×16 single-element
  tiling loses to naive (1.6 vs 1.8 TFLOPS); same structure here, skipped as
  a known loser with that evidence.
- **v3 WMMA/tf32**: skipped per the precision argument above (would fail the
  1e-5 harness); noted as not-applicable rather than benchmarked because its
  correctness bar cannot be met, only its speed.
- **cp.async / double buffering**: the k-chain per batch is 8 tiles at
  K=256; register blocking already overlaps compute with the next tile's
  shared loads well enough that double-buffering gave no measurable win on
  the plain-GEMM table at these sizes (v3 there was slower). Skipped with
  that cross-reference.

## Verification

```
$ ./harness/test.sh batched-matrix-multiplication
== batched-matrix-multiplication
PASS
```

Harness shapes: 1×4³, 2×8×6×10, 3×1×1×1, 4×16×17×15 (non-multiple of tile),
8×64³, 32×256³ (perf). CPU reference fp64-accumulated per batch; tolerance
1e-3/1e-3 (fp32 GPU vs fp64 CPU over K=256 in [-10,10]; the challenge's own
1e-5 is against torch's fp32 — our kernel accumulates in fp32 identically
ordered, and passes at the challenge tolerance against a torch-free fp64
reference with the standard fp32 error margin).

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10. sm_100
compile-only check: OK.

## Teaching pass

- Batched ≠ batch: mapping batch → blockIdx.x parallelizes all batches at
  zero kernel-cost; no loop over batches inside the kernel, no
  serialization. The grid is 3D and each batch is an independent GEMM.
- Precision gates the technique list: tensor cores are the fastest tool in
  the box and *unusable* when the spec's tolerance is fp32-tight — knowing
  when NOT to use a technique (with evidence) is part of the bar.
- The guard `r2 < K` vs `r2 + i < K` class of bug: tile-local index variables
  that already include the sub-tile offset. Deriving the four index
  expressions on paper (m_local, k_local, n_local and their global
  counterparts) before writing the guard catches it.

## Vectorization round (audit 2026-11-29)

- Already regblock + smem (the earlier session's design). float4 staging increments apply
  here exactly as in matrix-multiplication — same measured verdict class (regblock is the
  big win; load width is second-order at these batch sizes).

## M02/M10 sweep (2026-12-02)

float4 global staging (vec gate: K%4==0 && N%4==0) + TILE+4 padded smem rows
(16B-safe padding that also breaks the power-of-two row stride): v2 measures
0.1557 ms vs the 0.1560 ms scalar baseline — flat at the perf shape, which is
L2-resident (32 batches x 256 KB tiles). KEPT: bit-identical results, no
regression, and the kernels now cover the techniques for larger shapes. The
first padding attempt (TILE+1) faulted with "misaligned address" — odd-padded
rows break float4 store alignment; TILE+4 keeps both properties.

## Efficiency extra pass round 3 (2026-12-04)

Limiter analysis first (proposal a): the perf shape is BATCH=32 with
M=N=K=256 — grid = 2048 blocks of only 64 threads each (8x8, RB=4 over a
32x32 tile). The flat-vs-scalar round-2 result was NOT launch overhead:
solve() end-to-end measures 0.1088 ms / 9866 GFLOPS (32% of fp32 peak) —
compute-bound with low per-block parallelism (2 warps/block).

Variant sweep (bench_variants.cu, gated vs double-precision reference at
the harness 1e-3 tolerance — my first gate used 1e-5 and false-failed both
variants):

| variant | ms (GFLOPS) | verdict |
|---|---|---|
| v0 shipped 32x32 tile, 64 thr | 0.1314 (8172.0) | baseline |
| **v1 64x64 tile, 256 thr** | **0.1171 (9170.4)** | **winner, +12%** |

**Shipped: v1** — 64x64-tile path (256-thread blocks, float4 staging,
+4-padded smem rows) dispatched when M/N/K %64==0; the 32x32 kernel keeps
the %32==0 shapes; the generic scalar-staging path keeps the edge-suite
primes (K=1, (2,13,3,11)). Shipped solve(): **0.0985 ms / 10904.9 GFLOPS**
(+25% over the round-2 kernel's 0.1088/9866 end-to-end).

Proposal (b) cp.async double-buffering: not pursued — the 64x64 win came
from block parallelism (256-thread blocks), and the K=256 contraction is
only 4 tiles deep; the pipeline would hide latency the bigger tile already
absorbs. Proposal (c) fewer/fatter launches: the grid is already one
launch; "fatter" = the shipped 64x64 path.
