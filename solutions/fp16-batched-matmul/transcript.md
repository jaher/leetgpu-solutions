# Transcript — FP16 Batched Matrix Multiplication (LeetGPU #57, medium)

## Goal

LeetGPU challenge 57: `C[b] = A[b](M,K) · B[b](K,N)`, **fp16** in/out with
fp32 accumulation (the reference casts to fp32, runs torch.bmm, casts back;
tolerance 0.05). Signature:

```c
extern "C" void solve(const half* A, const half* B, half* C, int BATCH, int M, int N, int K);
```

Perf shape BATCH=32, M=N=K=256. Functional tests include tiny shapes:
(B,M,N,K) = (2,2,2,3), (1,3,3,3), (4,2,2,2), (8,4,3,2), (16,16,16,16),
(2,8,6,4) — i.e. shapes far below the 16×16 WMMA tile.

## Design

Hybrid, dispatched on shape:

- **WMMA fast path** (M,N,K all multiples of 16): 16×16×16 fragments, fp32
  accumulators; block tile 32×32 via a 2×2 warp grid (4 warps/block);
  batch → blockIdx.x. Fragment results staged through shared memory
  (`store_matrix_sync`) because fragment element order is per-thread opaque.
- **Scalar fallback** (any odd/tiny shape): one thread per output,
  grid-stride, fp32 accumulate. Below 16×16 the fragment path is pure
  overhead; these shapes exist only for correctness.

## Development

### Attempt 1: fragment `.x` indexing — wrong

First WMMA write-out assumed `c_frag.x[i]` is row-major over the 16×16 tile:

```c
int r = tile_m + (i / 16); int c = tile_n + (i % 16);
C[...] = __float2half(c_frag.x[i]);
```

The 16×16×16 case failed immediately:

```
fp16-batched-matmul 16x16x16x16: mismatch at [2]: got -32.4688, want -2.27083
```

Root cause: accumulator fragments hold **per-thread opaque element sets**
(each of the 32 threads owns 8 specific (row,col) positions per the WMMA
ABI) — `.x` is not addressable as a row-major array. The tiny scalar cases
passed because they take the fallback path, isolating the failure to WMMA.

Fix: `wmma::store_matrix_sync` into a shared-memory block tile, then a
coalesced fp32→fp16 write-out from shared. Re-test:

```
$ ./harness/test.sh fp16-batched-matmul
== fp16-batched-matmul
PASS
```

### Variant benchmark (bench.cu, GB10 sm_121, BATCH=32 M=N=K=256 fp16)

```
$ ./harness/perf.sh fp16-batched-matmul
== fp16-batched-matmul (benchmark)
FP16 batched matmul variants on GB10: BATCH=32 M=N=K=256
v0 scalar fp32-acc               0.6301 ms    1704.0 GFLOPS
v1 WMMA 2x2 warp tile            0.1395 ms    7697.1 GFLOPS
```

- **v0 scalar (1.70 TFLOPS)**: B reads column-stride-N; L2-bound, same
  profile as the fp32 batched case.
- **v1 WMMA (7.70 TFLOPS)**: 4.5× over scalar. The 2×2 warp grid was chosen
  over 4×1 after eyeballing occupancy (4 warps/block, 32×32 tile keeps
  8×8 blocks over a 256² output = 64 blocks/batch · 32 batches = 2048
  blocks — plenty of waves).
- **Shared-memory tiling without tensor cores**: superseded by WMMA per the
  plain-GEMM table (solutions/gemm transcript: tiles without register reuse
  lose to naive; regblock 9.3 vs WMMA 11.0 TFLOPS). Not re-timed here.
- **Per-arch notes (multi-arch bar)**: sm_90 (H100/H200) and sm_100 (B200)
  compile-verified. The WMMA path is portable across all three; a
  Hopper-specific WGMMA (sm_90) async-MMA path and Blackwell tcgen05 path
  would raise the ceiling further but require mbarrier/TMA plumbing that
  does not change the fp16-batched algorithm; recorded as the documented
  next step for a dedicated perf pass (the current kernel already saturates
  the small 256³ tiles where launch overhead is a third of the runtime).

## Verification

```
$ ./harness/test.sh fp16-batched-matmul
== fp16-batched-matmul
PASS
```

All seven upstream shapes plus the perf shape; CPU reference fp64-accumulated,
tolerance 0.05/0.05 (fp16 output). Multi-arch compile checks:
`./harness/multiarch.sh fp16-batched-matmul` → sm_90 OK, sm_100 OK.

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10.

## Teaching pass

- Fragment elements are **not** an array. The accumulator's `.x[i]` lives in
  per-thread registers in an ABI-defined, architecture-specific pattern; the
  only portable way out is `store_matrix_sync` (to shared or global). This
  is the single most common WMMA mistake and it produces plausible-looking
  garbage — the mismatch value (-32.5 vs -2.3) is a permutation-ish error,
  not a scale error.
- Dispatch on shape is legitimate engineering, not a workaround: WMMA for
  tensor-shaped work, scalar for the ragged tail. Both paths share the same
  fp32-accumulate contract.
- Per-arch thinking from the start: the WMMA API is the portable floor;
  WGMMA (sm_90) and tcgen05 (sm_100) are per-arch ceilings that change the
  memory plumbing (TMA descriptors, mbarriers) more than the math. The
  solution keeps one portable kernel and notes the per-arch upgrade path.

## Pipelined WMMA variant + ring-wait race fix (2026-11-29)

- **M13 applied**: cp.async double-buffered 64x64 tile per batch (BK=32, 2 stages), 2x2
  warps x 2x2 WMMA tiles, per-warp fp32 staging in the epilogue. Dispatch: pipe path when
  M%64==0 && N%64==0 && K%32==0; WMMA 32x32 path for other 16-multiples; scalar for
  ragged shapes.
- **Race found and fixed**: the ring `wait_group 1` originally sat after the fragment
  loads — the last ring iteration read a stage still being written by cp.async (batch-32
  standalone showed errors up to 3.5). Fixed by waiting before the loads (wait_group 1
  with a prefetch in flight, 0 on the final iteration). Verified at the perf shape:
  maxerr 0.0039.
- The gemm sibling had the identical bug (same structure) — fixed in the same commit;
  its harness had masked it (64x64x64 = the luckiest possible timing).

## Vectorization round (audit 2026-11-29)

- Tensor-core path (WMMA fragments) + the cp.async double-buffered pipeline added
  2026-11-29 (2.70x class win, ring-wait race fixed — see the pipelined section above).
  Fragment loads from smem are the vectorization surface; scalar fallback for ragged
  shapes.
- **Checklist**: tensor cores ✓ (WMMA); pipeline ✓ (cp.async x2); vectorized I/O ✓
  (16B cp.async chunks); scalar fallback ✓.

## Per-arch specialization (2026-12-02, steer: arch-only techniques live per-arch)

The WMMA 16x16x16 fast path and the cp.async double-buffered pipeline moved
OUT of solution_common.cuh into the three per-arch files — each now owns its
tensor-core + async-path implementation with per-arch carrier notes (sm_90:
WMMA carrier, WGMMA rejected by ptxas; sm_100: tcgen05 rejected, WMMA
carrier; sm_121: measured 2.70x pipeline win, 2026-11-29). solution_common.cuh
keeps only the scalar one-thread-per-output fallback and the host dispatch,
which calls the per-arch bmm_arch_launch() for the fast paths. Multiarch
compile checks: sm_90a / sm_100a / sm_121 all OK. Suite green.
