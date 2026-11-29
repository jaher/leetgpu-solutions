# Transcript — GEMM (LeetGPU #22, medium)

## Goal

LeetGPU challenge 22: `C = alpha·A·B + beta·C` where A(M,K), B(K,N), C(M,N)
are **fp16** tensors (row-major), alpha/beta fp32 scalars. The reference
computes in fp32 and rounds back to fp16; tolerance atol=rtol=0.05 (fp16
output rounding). Perf shape M=N=K=1024. Signature:

```c
extern "C" void solve(const half* A, const half* B, half* C, int M, int N, int K,
                      float alpha, float beta);
```

## Design targets (per PERFORMANCE.md)

Full technique exploration: naive, shared-memory tiling (16/32), double
buffering, register blocking, WMMA tensor cores, cp.async. Benchmarked with
`bench.cu` on the GB10 at the perf shape; winner becomes solution.cu.

## Development

### Variant benchmark (bench.cu, GB10 sm_121, M=N=K=1024, fp16 in/out fp32 acc)

```
$ ./harness/perf.sh gemm
== gemm (benchmark)
GEMM variants on GB10 (sm_121): M=N=K=1024, fp16 in/out fp32 acc
v0 naive (current solution.cu)            1.207 ms    1778.8 GFLOPS
v1 smem tile 16x16                        1.332 ms    1611.8 GFLOPS
v2 smem tile 32x32                        1.373 ms    1564.6 GFLOPS
v3 smem 32x32 double-buffer               1.452 ms    1478.5 GFLOPS
v4 tile 64x64 regblock 4x4                0.232 ms    9262.3 GFLOPS
v6 WMMA 16x16x16 tensor core              0.195 ms   10994.8 GFLOPS
```

Reading the numbers:

- **v0 naive (1.79 TFLOPS)** — the fp16 loads from B go column-stride-N; B
  traffic is 2·K bytes per thread-column, entirely L2-bound.
- **v1/v2 smem tiles (1.5–1.6 TFLOPS)** — SLOWER than naive. The 16×16 and
  32×32 tiles load one element per thread per tile with no register reuse:
  the shared roundtrip adds sync overhead and each thread still does one
  MAC per cycle. Not worth it without register blocking.
- **v3 double-buffer (1.48 TFLOPS)** — slower still: with no compute
  intensity per thread, prefetching into a second buffer just doubles shared
  traffic. Double buffering pays only when the compute loop is long enough
  to hide the loads (see v4).
- **v4 register blocking 4×4 (9.26 TFLOPS)** — 5.2× over naive. Each thread
  computes a 4×4 output patch from registers (16 FMAs per 8 smem loads);
  the arithmetic intensity per shared-memory read jumps 16×.
- **v6 WMMA (10.99 TFLOPS)** — wins. 16×16×16 fp16 fragments on the
  Blackwell tensor cores, fp32 accumulate. 6.2× over naive, 1.19× over v4.
- **cp.async / TMA**: not applicable at this shape in the WMMA variant —
  the whole B matrix slice for a k-tile fits the fragment loads, which the
  hardware already pipelines through the MMA pipeline; there is no
  load-compute serialization left to overlap at 1024³ (the kernel is ~0.2 ms
  against ~0.05 ms of launch overhead). Not measured further.
- **float4 vectorization**: applies to v0–v4 only (fp16 half2/half4 loads);
  for WMMA the fragment loads are already 128-bit per warp lane. Skipped for
  the winner with that evidence.

### Making WMMA correct for all shapes

First WMMA correctness attempt failed on non-multiple-of-16 shapes
(M=17, N=33, K=21):

```
MISMATCH (0,0): got 1.90324e-41 want 1.54591
```

Two causes were untangled in sequence:

1. **My debug read was broken** — `cudaMemcpy(&got, C+..., 2)` copies 2 bytes
   into a 4-byte float, leaving the upper half uninitialized. Fixed by
   reading the half bits and converting properly. After that fix the padded
   kernel passed.
2. **Partial tiles read out of bounds** — `load_matrix_sync` has no masking;
   a 16×16 fragment at tile edge (row 16 of a 17-row matrix) reads rows
   16–31 of the buffer. Fix: stage A and B into zero-filled 16-aligned
   padded buffers (`Ap: M16×K16`, `Bp: K16×N16`), run the full padded domain,
   and write back only in-bounds C elements. Zero padding contributes
   exactly nothing to the accumulations.

Verified minimal pieces on the way (`/tmp/wmma_dbg.cu` single tile,
`/tmp/wmma_pad3.cu` padded k-loop):

```
C[0][0] = 32 (want 1*2*16 = 32)     # single 16x16x16 tile, exact
C[0][0] = 42 (want 42)              # padded K16=32 loop, k-tiles accumulate
```

### Final solution

`solution.cu` = WMMA kernel + padded staging (skipped entirely when
M,N,K are already multiples of 16 — the common perf case — to avoid the
extra copies).

## Verification

```
$ ./harness/test.sh gemm
== gemm
PASS
```

Harness shapes: 16³ (α=1,β=0), 16³ (α=1,β=1), 32³ (α=0.5,β=0.5), 16×32×16,
1×1×1 (α=2,β=−1), 64³, and the perf shape 1024³ — CPU reference in fp64,
tolerance 0.05/0.05 (fp16 output).

Toolchain: nvcc 13.0 (`V13.0.88`), `-O3 -arch=sm_121 -Xptxas -O3`, GB10.
sm_100 (B200) compile-only: `nvcc -O2 -arch=sm_100 -c solution.cu` — OK.

## Teaching pass

- Tensor cores are not a micro-optimization here; they are a 6× wall. The
  catch is shape discipline: WMMA fragments are 16×16×16, unmasked, so
  arbitrary shapes need padded staging — the cost is two small copies
  (M·K + K·N halves) plus two memsets, negligible against a 1024³ GEMM but
  paid on every odd-shape call.
- The fragment ld-layout insight: `matrix_b` with `row_major` and ldb=N
  reads B[k][n] directly — no transposed copy of B needed, because row-major
  B *is* the (k, n) layout the fragment wants.
- The variant table also shows the counter-intuitive result that small smem
  tiles can be *slower* than naive: tiling without register-level reuse just
  adds `__syncthreads` traffic. Register blocking (v4) is the step that makes
  tiling pay; WMMA supersedes both.
- beta handling stays elementwise after the fragment store (fp16 C read,
  scaled add, fp16 write) — the accumulator fragment is fp32 either way, and
  this keeps the alpha/beta semantics bit-compatible with the fp32-compute
  reference.

## Per-arch variants (one-file-per-arch audit 2026-11-29)

- `solution_sm121.cu`: WMMA 16x16x16 (11 TFLOPS on GB10, runtime-verified) — unchanged.
- `solution_sm90.cu` (H100/H200): mma.sync m16n8k16 f16 tensor cores, 128x128 block tile
  (Hopper 228 KB smem), double-buffered cp.async K-pipeline, 4 warps x 64x64 chunks,
  fp32 accum, alpha/beta epilogue.
- `solution_sm100.cu` (B200): same tensor-core core with cp.async.bulk (1-D TMA) +
  mbarrier-tracked stage loads.
- **Toolchain finding (verified on this box, 2026-11-29)**: CUDA 13.0's ptxas removed the
  arch-specific targets `sm_90a` and `sm_100a`. wgmma.mma_async/commit_group/wait_group are
  rejected with "not supported on .target 'sm_90'" and tcgen05.* with "not supported on
  .target 'sm_100'", for every -arch flag (sm_90a/compute_90a/sm_100a all map to base
  targets). wgmma and tcgen05 are therefore NOT implementable under the installed CUDA 13.0;
  mma.sync compiles on sm_90, sm_100 and sm_121 and is the supported tensor-core path on all
  three. cp.async and cp.async.bulk+mbarrier DO compile on all three targets and are used in
  the sm90/sm100 variants. If a CUDA 12.x toolchain (or a fixed 13.x) becomes available,
  wgmma (sm_90) and tcgen05+TMEM (sm_100) variants should be revisited per G36-G38.
- STATUS: sm90/sm100 files compile-verified (-arch=sm_90 / sm_100); runtime verification on
  those architectures pending hardware access. GB10 runtime is the sm121 file.

## Pipelined WMMA variant (Modular-digest audit 2026-11-29)

- **M13 applied on sm121**: cp.async double-buffered K-staging (BK=32, 2 stages) behind the
  WMMA tensor-core path, 64x64 block tile (2x2 warps x 2x2 WMMA 16x16 tiles each), smem
  fragments instead of direct global fragment loads. Dispatch: pipelined path when
  M%64==0 && N%64==0 && K%32==0; the unpipelined 32x32 WMMA path handles ragged shapes.
- **Bench** (2048^3 fp16, 20 iters, GB10): unpipelined WMMA **1.649 ms** (10.4 TFLOPS) →
  pipelined **0.611 ms** (28.1 TFLOPS) — **2.70x**. Confirms Modular's "pipelining is the
  jump over unpipelined tensor cores" (their 4x on B200; 2.7x here at the 64x64-tile scale
  the GB10 smem budget allows).
- **Development bug (found by harness)**: the epilogue used ONE shared staging buffer for
  all 4 warps — warp-to-warp race between store_matrix_sync and the read-back (wrong
  results at 64x64x64). Fixed with per-warp staging `sc[4][256]` + `__syncwarp()` (each
  warp owns its buffer; no cross-warp sync needed in the epilogue).
- **Checklist updates**: M13 multi-stage pipeline ✓ (cp.async x2 stages); M02 cp.async ✓;
  M09 fragment model ✓ (pre-existing); tensor cores ✓ (WMMA, pre-existing).

## Ring-wait race fix (2026-11-29, post-commit verification)

- The pipelined WMMA epilogue initially PASSED the harness but a deeper standalone
  correctness sweep at other shapes exposed a **cp.async ring-wait race**: the
  `wait_group 1` sat AFTER the fragment loads, so the final ring iteration read a stage
  whose cp.asyncs were still in flight (with nstages=2 the window is the whole second
  tile — errors up to 3.5 at BATCH=32 64^3 in the sibling bmm kernel).
- **Fix**: issue the prefetch, then `wait_group 1` (or 0 when nothing was issued on the
  last iteration) BEFORE the fragment loads; `__syncthreads` after. Verified: harness PASS
  both gemm and fp16-batched-matmul; standalone maxerr 0.0039 (fp16 rounding level) at
  the 32x256x256x256 perf shape.
- Perf unchanged: 2.69x over unpipelined WMMA (1.656 -> 0.616 ms at 2048^3).

## Ring-wait fixes on the per-arch variants (2026-11-29)

- **sm90 file**: had the same wait-after-compute race as the sm121 WMMA kernel (last ring
  iteration reads a stage still in flight). Fixed identically: prefetch -> wait_group 1/0
  -> syncthreads -> fragment loads. Compile-verified sm_90.
- **sm100 file**: the bulk-copy loop drained ALL groups after the compute (wait_group 0 in
  the same iteration as the prefetch issue) — correct but serializing: the prefetch never
  overlapped the MMA. Restructured to prefetch -> wait_group 1/0 -> compute so the
  prefetch overlaps. Also noted: the kernel issues mbarrier expect_tx for tracking but
  consumes via bulk wait_groups — the mbarrier is redundant protocol here; kept as-is
  since the bulk-group wait is the correctness-relevant one. Compile-verified sm_100.
- Runtime verification of the sm90/sm100 files remains pending hardware access (GB10 is
  the runtime box); the ring protocol is shared with the runtime-verified sm121 fix.
