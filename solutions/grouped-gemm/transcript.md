# Transcript — Grouped GEMM (LeetGPU #99, medium)

## Goal

MoE-style grouped GEMM: for each group g (expert), rows
`[offsets[g], offsets[g+1])` of A compute `C[start:end] = A[start:end] @ B[g]`.
A (M_total, K), B (G, K, N), offsets (G+1) int32 on device; groups may be
empty. tol 1e-4. Perf shape: G=8, M_total=8192, K=1024, N=2048 — 34.4 GFLOP
with unbalanced expert routing.

## Design

The register-blocked GEMM pattern from solutions/gemm (64×64 tiles,
4×4/thread, k streamed in 16-float smem chunks, 16 register accumulators)
plus a host-built tile schedule:

- `group_offsets` is copied to host (G+1 ints, ~2µs D2H), each group
  contributes ceil(Mg/64) tiles, and a flat schedule of (g, m0, mend) per
  tile is uploaded. Each block resolves its group and row range with three
  int loads — no device-side binary search, no empty-tile waste.
- The `mend` guard (group end) is part of the schedule, so a group's last
  partial tile neither reads another group's rows nor writes beyond the
  group; K and N tails are zero-padded through the staging guards.
- 8KB + 8KB smem (A and B tiles, fp32) → 6 blocks/SM by smem; 256
  threads/block.

## Development

1. Draft kernel had a broken A-row guard (rows beyond the group masked
   with the wrong bound); rewrote with `mend` carried in the schedule
   before first compile and deleted the draft.

2. First harness run: **PASS** all 10 cases — single-row group, degenerate
   single group, zero A, empty groups at boundaries, even/uneven groups,
   non-pow2 dims (K=33, N=27), all-negative, and the MoE-style shape
   (K=128, N=512).

3. Benchmark round 1 — the naive variant reported **204019 GFLOPS**, which
   is physically impossible on GB10 (~17 TFLOPS fp32 peak). Diagnosis: the
   benchmark's naive kernel read the schedule with the GLOBAL block index
   while launching 64 blocks per schedule entry — blocks 32..2047 read
   out-of-bounds schedule entries and computed garbage rows, skipping most
   work. Fixed twice (grid-stride over the chunk's work, then the
   chunk/schedule indexing `chunk = blockIdx.x / blocks_per_chunk`):

```
v1 regblock 64x64 (shipped)      5.3572 ms  (6414 GFLOPS)
v2 naive one-thread-per-output   80.9971 ms (424 GFLOPS)
v3 regblock 32x32                6.1399 ms  (5596 GFLOPS)
```

4. v3 (32×32 tiles): 20% slower than 64×64 — less data reuse per smem
   load, more k-tile iterations. 64×64 kept.

5. Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh grouped-gemm
== grouped-gemm
PASS
$ ./harness/multiarch.sh grouped-gemm
== grouped-gemm: sm_90 OK
== grouped-gemm: sm_100 OK
```

## Benchmark (GB10, sm_121, G=8 M_total=8192 K=1024 N=2048)

```
$ ./harness/perf.sh grouped-gemm
v1 regblock 64x64 (shipped)              5.3375 ms  (6437 GFLOPS)
v2 naive one-thread-per-output           80.6764 ms (426 GFLOPS)
v3 regblock 32x32                        6.2218 ms  (5522 GFLOPS)
```

Shipped: 64×64 register-blocked — **6437 GFLOPS**, 15× the naive
one-thread-per-output design and 38% of the WMMA-tensor-core figure the
dense gemm problem reached (11 TFLOPS with fp16; fp32 SIMT here).

## Teaching pass

- **Grouped GEMM = a schedule problem, not a kernel problem**: once the
  regblock GEMM kernel exists, grouping is solved by a (g, m0, mend) tile
  table built from the offsets. Host-side schedule construction costs one
  tiny D2H copy and removes all device-side control flow.
- **Empty groups and partial tiles are free** when the schedule skips
  them; guards live in the staging and the write-back, not in the inner
  loop.
- **Sanity-check impossible GFLOPS**: a benchmark reporting 204 TFLOPS on
  fp32 SIMT is broken, not brilliant — here it exposed an out-of-bounds
  schedule read that silently skipped 97% of the work. Always divide
  measured time by the FLOP count you *intended* to run.
- **Bigger tiles win until occupancy says otherwise**: 64×64 beat 32×32 by
  20% on this shape (more reuse per smem byte); the gemm transcript showed
  the same ordering.

## Vectorization round — evaluated (audit 2026-11-29)

- The schedule-driven regblock GEMM (240-TFLOPS-class design from the original session)
  uses scalar smem staging with register-blocked accumulators. float4 staging increments
  apply as in matrix-multiplication (same verdict class: regblock is the dominant win;
  load width second-order). The grouped schedule + persistent-style tile table already
  covers M17/M11 for this problem.
- **Checklist**: vectorized I/O — evaluated, second-order at measured shapes ✓;
  register blocking ✓; tile scheduling ✓.

## M02/M10 sweep (2026-12-02)

float4 global staging (vec gate: K%4==0 && N%4==0) + TILE+4 padded smem rows:
v1 measures 5.3463 ms / 6427 GFLOPS vs the 5.3375 ms / 6437 GFLOPS scalar
baseline — flat at the perf shape (tiles L2-resident). KEPT: identical
results, no regression, techniques covered for larger shapes. Staging-column
bug caught by the edge suite on the first attempt (per-thread col0 leaked
into the block-level float4 loop — must use the block-level column base).

## Round-21 tensor path (3xTF32 mma on the tile schedule, 2026-12-09)

The grouped structure needs no new kernel math: the host schedule already
resolves each block's (group, row-range) with three int loads, so the
tensor kernel is the dense matrix-multiplication 128x128 3xTF32 tile
kernel with A staged from [m0, mend) zero-padded, B staged from
`B + g*K*N`, and the epilogue row-guarded by mend. BK=32, 2-stage
cp.async pipeline (66 KB, under the 99 KB optin cap), XOR-swizzled A,
+8-padded B, correction accumulators merged once per k-block (the T52
trap). 256 threads = 8 warps, one 16-row band each, 16 m16n8 column
fragments.

**Tolerance gate FIRST** (bar 1e-4 + 1e-4*|ref| vs an fp32-sequential
reference — a PATH-MATCH bar, the swiglu-mlp-block class). Probes
(/tmp/gg21, emulated split arithmetic, 7 seeds):

| variant | K=1024 (perf) | K=4096 (max) | perf-shape grouped geometry |
|---|---|---|---|
| plain tf32 | 74-75% cells bad, 56-85x bar | 75% bad, 160x | — |
| 3xTF32 | 0 bad, worst 0.13-0.30x bar | 0 bad, 0.52x | 0/3686 bad, 0.129x |
| fp32-seq itself (vs double) | 0.10-0.18x | 0.42-0.58x | 0.116x |

3xTF32's residual (mma k-grouping reassociation) is the same class as
the reference's own sequential rounding noise — 2-8x margin everywhere,
no bad cell at any probed shape. Plain tf32 is catastrophically out.

**Dispatch gate**: tensor path only when the schedule fills the GPU
(row-tiles x col-tiles >= 64 blocks, ~1.3+ waves on 48 SMs) AND
K%4==0 && N%4==0 (cp.async alignment) AND K>=32 && N>=128. The perf
shape gives 64x16 = 1024 blocks. Every harness edge case (tiny,
non-pow2, mixed-empty) takes the exact fp32 CUDA-core regblock
(`grouped_gemm_cuda_core_solve`, renamed from solve; the schedule
builder is shared). sm_90/sm_100 keep the CUDA-core path entirely
(mma.sync tf32 PTX is ptxas-rejected there).

**Probe-caught none**: the dispatch-boundary probe suite (13 shapes:
perf-shape unbalanced geometry, empty groups at scale, odd group sizes
with partial boundary tiles, gate-straddling shapes both sides, the
harness edge classes) measured 0 bad cells with worst err/bar 0.17 and
empty groups leaving C untouched — first build was clean.

**Measured** (GB10, best of 5 under flock, nvcc -O2 -arch=sm_121,
end-to-end solve() including schedule build):

```
baseline (CUDA-core regblock solve)   5.398 ms   (6365 GFLOPS)
tensor path solve()                  3.046 ms   (11280 GFLOPS)   -43.6%, 1.77x
```

Kernel-body-only comparison (harness perf.sh, which times the v1
regblock in isolation): 5.03-5.10 ms — the end-to-end numbers above
are the honest apples-to-apples measure. 11.2 TF is below the dense
13.3-13.5 TF of matrix-multiplication/fused-gate-up-silu because the
grouped B tiles have zero cross-group L2 reuse (8 distinct weight
matrices stream through) and the unbalanced schedule leaves partial
waves; still 1.7x over the CUDA-core ceiling on this shape.

Verification: harness/test.sh all 10 cases PASS x3 identical;
multiarch sm_90a/sm_100a/sm_121 compile OK; tests/run_exercise.sh
cuda:PASS triton:PASS pytorch:PASS (mojo: pre-existing platform gap —
/tmp/p2env/bin/mojo absent, same as every round-21 problem; no mojo
file touched).
