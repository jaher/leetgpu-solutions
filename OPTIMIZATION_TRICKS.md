# CUDA Kernel Optimization Tricks — LeetGPU Reference

**Audience:** the LeetGPU solving session (repo `jaher/leetgpu-solutions`). Expert
agent writing raw CUDA kernels. **50 tricks**, numbered T01–T50 for reference.

**Ground rules for this repo (do not violate while applying any trick below):**
- Submitted code must be self-contained CUDA + inline PTX. LeetGPU forbids external
  libraries: **no cuBLAS, no CUTLASS, no CUB device APIs, no Thrust** in the
  submitted file. Use their *patterns* hand-rolled. Toolkit headers
  (`cooperative_groups`, `cuda_pipeline`, `cuda_fp16.h`, libcu++) are part of the
  CUDA toolkit, not external libraries.
- Every solution is verified locally on the **GB10 (sm_121)** and must
  **compile** for sm_90 and sm_100. Runtime verification for sm_90/sm_100 is
  impossible here — compile-only. Never claim an sm_90/sm_100 kernel is
  "verified", only "compile-verified".
- The no-exceptions performance bar applies **per architecture**: every problem,
  including trivial ones, gets full technique exploration and per-variant
  benchmarking on each target arch.

## Architecture map — the one fact that changes everything

"Blackwell" is **two different architectures**. Code written for one does not run
on the other.

| | sm_90 Hopper (H100/H200) | sm_100 Blackwell DC (B200) | sm_121 Blackwell consumer (GB10) |
|---|---|---|---|
| Tensor-core instruction | `wgmma.mma_async` (warpgroup, 128 thr) | `tcgen05.mma` (single thread) | extended `mma.sync` (warp, 32 thr) |
| Accumulator lives in | registers | **TMEM** (256 KB/SM, dedicated) | registers |
| Tensor Memory (TMEM) | none | 256 KB/SM | **none** |
| Shared mem / SM | 228 KB | 228 KB | **128 KB** |
| Max warps / SM | 64 | 64 | **48** |
| Tensor cores / SM | 4 | 4 | **1** |
| TMA | v1, multicast | v2, multicast | **yes, but NO multicast** |
| Thread-block clusters / DSMEM | up to 16 CTAs, DSMEM yes | yes | **1x1x1 only, NO DSMEM** |
| New dtypes | FP8 (E4M3/E5M2) | FP4 (NVFP4), FP6, MX block scaling | FP4 via `mma.kind::mxf4.block_scale` (needs `sm_121f`) |
| L2 | 50 MB | 126 MB | ~16 MB SLC (shared with CPU) |
| Memory | H100 3.35 TB/s HBM3; H200 4.8 TB/s HBM3e | 7.7 TB/s HBM3e, 180 GB | **273 GB/s LPDDR5X unified, 128 GB** |
| SMs | 132 | 148 | **48** |
| Build target | `sm_90a` for arch-specific features | `sm_100a` for tcgen05 etc. | `sm_121` (`sm_121f` for mxf4) |

Sources: NVIDIA compute-capability table; backend.ai "Is DGX Spark Actually
Blackwell?"; robertz.co "Blackwell four ways"; ferret Blackwell B200 deep-dive;
cuBLASDx supermma API card (consumer Blackwell uses `mma.sync` only);
spark-vllm-mxfp4 SM121 technical guide (1x1x1 cluster, no DSMEM, TMA no
multicast); CUDA Features Archive 13.1 (sm_121 in 12.9, 32-byte vector
alignment, register spill to shared memory).

**Consequences:**
- A WGMMA kernel written for sm_90 **will not compile or run on sm_121**.
  A tcgen05 kernel written for sm_100 **will not run on sm_121**.
- The GB10 is **bandwidth-starved** (273 GB/s vs 7.7 TB/s on B200) and
  **tensor-core-starved** (1 TC/SM vs 4). On GB10, arithmetic intensity and
  bytes moved matter far more than on B200; on B200, tensor-core throughput
  and TMEM management matter more.
- Per-arch code paths are mandatory. Dispatch on `__CUDA_ARCH__`
  (`900`, `1000`, `1201`) or build separate variants and select at runtime
  with `cudaGetDeviceProperties`. Never a lowest-common-denominator kernel.

**Build flags used by this repo (nvcc 13.0):**
```
-arch=sm_90a   # H100/H200, arch-specific (WGMMA, TMA multicast)
-arch=sm_100a  # B200, arch-specific (tcgen05, TMEM)
-arch=sm_121   # GB10 local verification
-arch=sm_121f  # GB10, only when using mxf4 block-scale MMA
```
`-O3 --use_fast_math` only where the 1e-5 tolerance allows it (see T43).
Always keep a `-lineinfo` build for `ncu` profiling.

---

# Part A — sm_90 Hopper (H100 / H200)

## T01 — WGMMA (warpgroup MMA): the only tensor-core path on Hopper
- **What:** `wgmma.mma_async` issues a matrix multiply from one warpgroup
  (128 threads = 4 warps). Operands come from shared memory (SS mode) or
  registers+shared (RS mode); accumulators live in registers.
  Canonical shapes: `m64nNk16` for FP16/BF16, `m64nNk32` for FP8.
  In CUTLASS: `SM90_64x128x16_F32F16F16_SS` etc. Hand-rolled: inline PTX
  `wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16`.
- **When:** every GEMM / attention / linear-layer kernel on sm_90. This is the
  single biggest jump in the classic progression: naive 0.38 TFLOPS →
  TMA+WGMMA 284 TFLOPS on H800 (Croqtile worklog).
- **Pattern:** one warpgroup per output tile; A/B staged in smem by TMA (T02);
  `wgmma.fence` before first use, `wgmma.commit_group` /
  `wgmma.wait_group` to bound in-flight groups.
- **Pitfalls:** WGMMA reads A/B from smem with strict core-matrix layouts —
  get the layout wrong and results are silently transposed/garbled, not a
  crash. Accumulators in registers cap tile size by register pressure
  (see T05). Requires `sm_90a`, not plain `sm_90`. Never use on sm_121
  (no WGMMA hardware) or sm_100 (use tcgen05 instead).

## T02 — TMA (Tensor Memory Accelerator): one thread moves a whole tile
- **What:** hardware unit that copies a multi-dimensional tile
  global→shared (or shared→global for stores) from a single thread issuing
  one instruction. Host creates a tensor map once
  (`cuTensorMapEncodeTiled`, or `cuda::experimental::tma` / CUTLASS
  `cute::copy` with a TMA atom); device issues
  `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes`.
- **When:** any kernel that stages tiles through smem (GEMM, attention,
  conv, stencil). Replaces per-thread address arithmetic + `cp.async`.
- **Pattern:** TMA load → `mbarrier` expect-tx → producer warp waits on
  barrier phase → consumers compute. Overlap with T03 pipeline.
- **Pitfalls:** tensor map needs 128-byte alignment of the base pointer and
  the smem destination; box dimensions must divide the tensor or use
  boundary handling (`CU_TENSOR_MAP_INTERLEAVE_NONE`,
  out-of-bounds fills zero only with the right mode). Descriptor creation is
  host-side per launch — cache it, do not rebuild per call. On sm_121 TMA
  works but without multicast (T20).

## T03 — mbarrier + multi-stage pipeline: overlap load and compute
- **What:** `mbarrier` is the async completion object for TMA/WGMMA.
  `mbarrier.init`, `mbarrier.arrive.expect_tx` (producer declares bytes),
  `mbarrier.try_wait.parity` (consumer waits on phase bit). Build a
  ring buffer of N smem stages (typically 3–5 for GEMM); while stage `i`
  computes, stage `i+1` loads.
- **When:** any tiled kernel. The pipeline is what converts TMA+WGMMA from
  fast to near-cuBLAS.
- **Pattern:** CUTLASS `PipelineTmaAsync` / `PipelineTmaMultiCastAsync`
  is the reference shape; hand-roll with one `mbarrier` per stage and a
  phase-bit array. Always `fence.proxy.async.shared::cta` after writing
  smem that TMA/WGMMA will read via the async proxy (T48).
- **Pitfalls:** phase-bit inversion bugs are the #1 pipeline bug — a
  missed phase flip deadlocks or reads stale data. `expect_tx` byte count
  must exactly equal the TMA transaction bytes. Keep stage count ≤ what
  fits in 228 KB smem after the output tile is reserved.

## T04 — Warp specialization: producers load, consumers compute
- **What:** split the CTA's warps into roles. One producer warp(group)
  issues TMA loads and manages the mbarrier pipeline; 1–3 consumer
  warpgroups run WGMMA and never touch global memory. In CUTLASS's
  cooperative kernel: producer warpgroup 40 regs/thread, consumers
  232 regs/thread.
- **When:** compute-bound GEMM/attention on sm_90. Worth ~5–15% over
  non-specialized at the same tile sizes; essential once WGMMA is in place.
- **Pattern:** `if (warp_idx == producer) { ... } else { ... }`, with
  `setmaxnreg` (T05) to give each role its register budget. Named barriers
  (`bar.sync` with barrier id) for fine-grained sync between roles.
- **Pitfalls:** producer warps must not hold the accumulator registers;
  a producer that accidentally participates in the MMA path destroys the
  register budget. Ping-pong variant (each consumer warpgroup owns its own
  tile) beats cooperative when tiles are small or K is short.

## T05 — setmaxnreg: per-warp register budgets
- **What:** `setmaxnreg.inc.sync.aligned.u32 N` / `.dec` lets a warp change
  its register allocation at runtime. Producers `.dec` to 32–56 regs,
  consumers `.inc` to 232–256. PTX: `setmaxnreg.inc.sync.aligned.u32 232;`
  or CUTLASS `cutlass::arch::warpgroup_reg_alloc<232>()` /
  `warpgroup_reg_dealloc<32>()`.
- **When:** any warp-specialized kernel (T04). Without it, all warps share
  one static budget and either producers waste registers or consumers spill.
- **Pitfalls:** only on sm_90+; must be executed uniformly by the whole
  warp; total across warpgroups must fit the SM register file (64K regs/SM).
  Increasing consumer regs lowers occupancy — that is the intended trade.
  On sm_100 this is largely unnecessary (accumulators live in TMEM, T12).

## T06 — Thread-block clusters + distributed shared memory (DSMEM)
- **What:** launch up to 16 CTAs as a cluster
  (`cudaLaunchKernelEx` + `cudaLaunchAttributeClusterDimension`, or
  `__cluster_dims__`). CTAs in a cluster can read each other's smem via
  `mapa.shared::cluster` / `cluster.map_shared_rank`, and synchronize with
  `barrier.cluster.arrive` / `cluster.sync()`.
- **When:** GEMM/attention where one tile is reused by several CTAs
  (T07 multicast), or reductions/synchronization across CTAs without going
  through global memory.
- **Pattern:** cluster dims (2,1,1) or (2,2,1) are the sweet spot for GEMM;
  larger clusters rarely help and reduce scheduling flexibility.
- **Pitfalls:** cluster size is capped by the device
  (`cudaDevAttrClusterLaunch`); a cluster occupies a whole GPC, so
  oversized clusters hurt occupancy. DSMEM reads are slower than local
  smem — use for reuse, not for hot data. **Not available on sm_121**
  (1x1x1 only, T21).

## T07 — TMA multicast: one load feeds many CTAs
- **What:** a single TMA load delivers the same tile to the smem of every
  CTA in a cluster (`cp.async.bulk.tensor...multicast::cluster`, mask
  selects destination CTAs). In FlashAttention-3, K and V tiles are
  multicast to all CTAs in the cluster.
- **When:** attention (K/V shared across query blocks), GEMM with cluster
  reuse of A or B tiles, conv with shared weights.
- **Pattern:** elect one CTA per cluster to issue the multicast; all CTAs
  wait on their own mbarrier for arrival. Combine with T06 cluster dims.
- **Pitfalls:** multicast mask bits map to cluster ranks — wrong mask =
  missing data on some CTAs (hangs on mbarrier wait). Only the issuing CTA
  pays the global-memory read; do not also issue a normal load of the same
  tile. **Not available on sm_121** (T20).

## T08 — FP8 WGMMA: double the tensor throughput
- **What:** WGMMA natively supports FP8 E4M3/E5M2 (`m64nNk32`).
  `__nv_fp8_e4m3` / `__nv_fp8_e5m2` types in `cuda_fp8.h`; conversion
  `__nv_cvt_fp8_to_fp32` / `cvt.rn.satfinite.f8x2.f32`. Per-tensor or
  per-block scales applied in the epilogue (or with `wgmma` scale-D).
- **When:** GEMM/attention where the problem tolerates FP8 (LeetGPU
  tolerance is 1e-5 relative — check per problem; many FP32 problems do
  NOT tolerate FP8, but FP8-input problems and quantized matmul do).
- **Pitfalls:** FP8 has ~3 decimal digits; accumulation must stay FP32.
  E4M3 max ~448, E5M2 ~57344 — pick per value range or you saturate.
  Scaling factors must be applied exactly once. Never silently substitute
  FP8 where the spec demands FP32 accuracy.

## T09 — Ping-pong vs cooperative consumer scheduling
- **What:** two ways to split consumer warpgroups. Cooperative: all
  consumer warpgroups compute halves of the *same* output tile (one
  WGMMA stream, better smem reuse). Ping-pong: each warpgroup owns its
  *own* tile and they alternate (better latency hiding when the K-loop is
  short or tiles are small).
- **When:** cooperative for large square GEMMs; ping-pong for skinny/small
  GEMMs, attention with short sequence, or when smem cannot hold a
  cooperative tile.
- **Pattern:** CUTLASS `sm90_gemm_tma_warpspecialized_cooperative.hpp`
  vs `..._pingpong.hpp`. Benchmark both (T50) — the winner flips with
  problem shape.
- **Pitfalls:** ping-pong needs 2x the smem for A/B staging (two tiles in
  flight); cooperative needs careful accumulator register accounting.

## T10 — TMA store epilogue: never write C with plain threads
- **What:** store the output tile with TMA
  (`cp.async.bulk.tensor.2d.global.shared::cta.bulk_group`) instead of
  per-thread global stores. Or `stmatrix` from registers to smem, then one
  TMA store. CUTLASS epilogue: `SM90_TMA_STORE` / TMA epilogue visitor.
- **When:** every tiled kernel's output. A TMA store frees all threads
  from store duty and keeps the epilogue off the critical path.
- **Pitfalls:** TMA store needs the accumulator in smem first (via
  `stmatrix` or TMEM→smem on sm_100) — budget that smem. `cp.async.bulk`
  commit/wait groups must be closed before kernel exit or data may be lost.
  For narrow/ragged outputs the TMA box must still be in-bounds or masked.

---

# Part B — sm_100 Blackwell DC (B200)

Everything in Part A that is not WGMMA-specific carries over (TMA concept,
pipelines, warp specialization, clusters, multicast). What changes is the
tensor-core path: WGMMA is gone, replaced by tcgen05 + TMEM.

## T11 — tcgen05.mma: single-thread tensor-core issue, TMEM accumulator
- **What:** `tcgen05.mma` is issued by **one thread** (not a warpgroup),
  reads operands directly from smem (no `ldmatrix`), and writes the
  accumulator to **Tensor Memory**, not registers. PTX (from PTX ISA 8.7):
  `tcgen05.mma.cta_group::1.kind::f16 [d], [a_desc], [b_desc], ...`
  with an instruction descriptor (`idesc`) packing dtypes/shapes.
  Max shapes: m128n256k16 (BF16, 1 CTA), m256n256k16 (2-CTA cooperative).
  Requires `sm_100a`.
- **When:** every GEMM/attention/linear kernel on sm_100. This replaces
  T01 wholesale.
- **Pattern:** allocate TMEM (`tcgen05.alloc`, T12), TMA-feed smem (T14),
  one elected thread issues `tcgen05.mma` per K-step, `tcgen05.commit` /
  wait on mbarrier. Epilogue reads TMEM via `tcgen05.ld` (T18).
- **Pitfalls:** tcgen05 and WGMMA are mutually exclusive code paths —
  guard with `#if __CUDA_ARCH__ >= 1000`. The `idesc` bit packing is
  easy to get wrong; validate against a small known-answer case first.
  Operand descriptors describe smem layouts — the swizzle mode in the
  descriptor must match the TMA swizzle (T28).

## T12 — TMEM (Tensor Memory): 256 KB/SM of accumulator space
- **What:** dedicated 256 KB/SM memory (128 lanes x 512 cols x 32-bit),
  addressed as a 2D grid, accessible only by the tensor-core unit.
  Allocate with `tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32
  [smem_slot], <cols>`; free with `tcgen05.dealloc`;
  `tcgen05.relinquish_alloc_permit` hands the allocation right to another
  warpgroup. Move data: `tcgen05.st` (reg→TMEM), `tcgen05.ld`
  (TMEM→reg), `tcgen05.cp` (smem→TMEM, async).
- **When:** any sm_100 tensor kernel. TMEM is what kills the register
  pressure that capped Hopper tile sizes.
- **Pattern:** one warp allocates TMEM for the CTA's accumulator at kernel
  start; hold it across the whole K-loop; release at the end. For
  multi-tile persistent kernels, allocate once and reuse.
- **Pitfalls:** TMEM is per-SM and finite — a 128x256 FP32 accumulator
  needs 128 cols; over-allocation blocks other CTAs on the SM (occupancy
  1 CTA/SM is normal for big GEMMs, but know it). Access latency on a
  TMEM miss is ~420 cycles (vs ~1000 for the Hopper register path) — still
  not free. `tcgen05.ld` of a full accumulator is expensive; prefer TMA
  store from TMEM where the epilogue allows (T18).

## T13 — 2-SM cooperative MMA: one MMA across two SMs
- **What:** two SMs cooperate on a single MMA (`cta_group::2`),
  reaching m256n256k16 BF16 — double the 1-CTA width. The two CTAs form a
  2-CTA cluster and share operand tiles.
- **When:** large GEMMs where a 256-row tile beats 128-row on arithmetic
  intensity. The Blackwell tuning guide's progression shows 2-SM MMA as
  the step from 80% → 86% of cuBLAS.
- **Pattern:** cluster dims (2,1,1); both CTAs issue their half; TMEM
  accumulators are per-SM and combined in the epilogue via DSMEM.
- **Pitfalls:** requires cluster launch (T06) and doubles the smem
  footprint for operands; if the problem is small, the 2-CTA overhead
  loses to 1-CTA. Benchmark (T50).

## T14 — TMA v2 + multicast on Blackwell
- **What:** same TMA as Hopper (T02) with multicast to cluster CTAs and
  improved async semantics. On sm_100, multicast + tcgen05 is the
  standard GEMM data path: one TMA multicast feeds A/B to the cluster,
  tcgen05 consumes from smem.
- **When:** GEMM/attention/conv on sm_100 — same applicability as T02+T07,
  but now the default, not the exception.
- **Pitfalls:** multicast mask semantics identical to Hopper; descriptor
  swizzle must match tcgen05's expectation (T11/T28). `fence.proxy.
  tensormap::generic` is required after writing a tensor map in smem
  before TMA/tcgen05 can see it.

## T15 — Cluster Launch Control (CLC): hardware tile scheduling
- **What:** hardware-level dynamic tile scheduling for persistent kernels.
  Instead of a software atomic work queue, CLC lets the hardware assign
  the next tile to the next free CTA in the cluster. Exposed through
  CUTLASS 4.x persistent kernels (static scheduling + CLC). The tuning
  guide's final step: persistent kernel + CLC reaches 98% of cuBLAS.
- **When:** persistent GEMM/conv kernels on sm_100 where tile count >>
  CTA count and tail effects matter.
- **Pattern:** use the CUTLASS persistent + CLC schedule shape; hand-rolled
  equivalent is an atomic-counter work queue (T31) — CLC is the hardware
  version of the same idea, with lower overhead.
- **Pitfalls:** CLC needs cluster launch; tile-to-CTA mapping becomes
  hardware-decided, so L2-friendly rasterization (T46) must be expressed
  through the CLC tile order, not manual assignment.

## T16 — NVFP4 / FP6 / MX block scaling: sub-byte tensor math
- **What:** sm_100 tensor cores natively consume FP4 (NVFP4, E2M1),
  FP6, and microscaled MX formats (block scales, e.g. MXFP4/MXFP8 with
  UE8M0 scales). Throughput ~2x FP8. `tcgen05` has FP4/FP6 variants with
  block-scale descriptors.
- **When:** quantized matmul / MoE / inference-style problems where the
  spec allows 4-bit inputs (LeetGPU has INT4/INT8 quantized matmul).
  Also useful as a *verification* tool: an FP4 path is never acceptable
  where FP32 output is specified.
- **Pitfalls:** block scales are per-32-element groups; wrong scale
  granularity = wrong results. Dequantization must happen in the tensor
  core, not as a separate pass, or the win evaporates. Never use for
  FP32-accuracy problems.

## T17 — Programmatic Dependent Launch (PDL): overlap kernels, not just tiles
- **What:** `cudaLaunchAttributeProgrammaticStreamSerialization` on the
  launch; inside the kernel, `cudaTriggerProgrammaticLaunchCompletion()`
  signals the next kernel may start, and `cudaGridDependencySynchronize()`
  waits for the previous kernel's completion point. Overlaps the *tail* of
  kernel N with the *head* of kernel N+1 (e.g. weight prefetch while the
  producer kernel still runs).
- **When:** multi-kernel pipelines (fused sequences, decode steps,
  GEMM-then-epilogue chains) where launch gaps are measurable.
- **Pitfalls:** only helps when the next kernel's early work is
  independent of the previous kernel's late work. Misplaced
  `cudaGridDependencySynchronize` serializes everything and is worse than
  no PDL. CUTLASS 4.3.4 added PDL examples — copy the shape, not the
  library.

## T18 — TMEM epilogue: overlap accumulator drain with the next tile
- **What:** on sm_100 the accumulator lives in TMEM, so the epilogue
  (scale, bias, activation, cast, store) reads from TMEM via
  `tcgen05.ld` while the next tile's MMA is already running — the
  "overlapping accumulator" optimization in CUTLASS Blackwell GEMMs.
  Prefer TMA store directly from smem after a `tcgen05.ld`→smem staging.
- **When:** every sm_100 GEMM epilogue. This is the difference between
  86% and 98% of cuBLAS in the tuning-guide progression.
- **Pitfalls:** `tcgen05.ld` of the whole accumulator at once stalls the
  tensor pipe; drain in slices interleaved with MMA issues. Holding TMEM
  across the epilogue blocks the next tile's allocation — release or
  double-buffer TMEM if the epilogue is long.

---

# Part C — sm_121 GB10 (the verification machine)

This is the architecture the session actually runs on. Everything here is
load-bearing: a trick that assumes WGMMA/tcgen05/TMEM/clusters **will fail
on this box**.

## T19 — supermma / extended mma.sync: the GB10 tensor-core path
- **What:** the only tensor-core instruction on sm_121 is warp-level
  `mma.sync.aligned` (Ampere-style, extended with FP4). NVIDIA's
  cuBLASDx calls this class `supermma`: "Some GPUs have neither wgmma nor
  tcgen05 — Ampere, Ada, and the consumer Blackwell parts SM 120 / SM 121 —
  so on them every tensor-core GEMM uses `supermma`."
  Shapes: `m16n8k16` (FP16), `m16n8k32` (FP8), `m16n8k64` (FP4, needs
  `sm_121f`).
- **When:** every tensor-core kernel on the GB10. This is the T01
  equivalent here.
- **Pattern:** warp loads fragments with `ldmatrix` (smem→registers),
  `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, accumulate in
  registers. Standard Ampere-style GEMM structure; Simon Boehm's SGEMM
  progression applies almost verbatim.
- **Pitfalls:** only **1 tensor core per SM** (vs 4 on RTX 5090/B200) —
  tensor throughput is the scarcest resource on this box; a kernel that is
  tensor-bound on B200 may be tensor-starved here. Accumulators in
  registers: large tiles spill (T26). Do not write `wgmma` or `tcgen05`
  code paths for sm_121 — guard them out with `#if __CUDA_ARCH__`.

## T20 — TMA works on GB10, but without multicast
- **What:** TMA (T02) is available on sm_121 for async global→smem
  copies, but **no multicast** and no cluster-wide delivery. Each CTA
  loads its own tiles independently.
- **When:** same as T02 — tiled kernels. TMA is still the best loader on
  GB10 (frees threads from address arithmetic).
- **Pitfalls:** any code path that relies on multicast (T07/T14) must be
  compiled out for sm_121. Do not try to emulate multicast with DSMEM —
  there is none (T21).

## T21 — No clusters, no DSMEM on GB10 (1x1x1 only)
- **What:** thread-block clusters are limited to **1x1x1** on sm_121;
  distributed shared memory does not exist. Every CTA is independent.
- **When:** affects every kernel design decision that assumed T06/T07.
- **Pattern:** replace cluster reuse with L2-friendly rasterization
  (T46) and larger per-CTA tiles. For reductions across CTAs, go through
  global memory + atomics (T44) or a second kernel.
- **Pitfalls:** `cudaLaunchAttributeClusterDimension` > 1 will fail at
  launch on sm_121. `mapa.shared::cluster` is meaningless here. Code
  that compiles for sm_90/sm_100 with clusters must have a separate
  sm_121 path — guard with `#if __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000`
  style conditions, or better, `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210`
  style dispatch. (Note: `__CUDA_ARCH__` is 1210 for sm_121.)

## T22 — 128 KB smem budget: tile sizes shrink vs Hopper/Blackwell
- **What:** 128 KB combined L1+smem per SM (vs 228 KB usable on sm_90/
  sm_100). Max dynamic smem per block is correspondingly smaller.
- **When:** every tiled kernel on GB10. A 128x128 FP16 tile pair that fits
  on H100 (2x128x64x2B = 32 KB per stage, 5 stages = 160 KB) does not fit
  here with the same stage count.
- **Pattern:** smaller tiles (64x64, 128x64), fewer pipeline stages
  (2–3 instead of 4–5), or split-K (T32) to keep tiles small while
  filling the machine. Use `cudaFuncAttributeMaxDynamicSharedMemorySize`
  and check `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- **Pitfalls:** `cudaFuncSetAttribute` failing silently leaves the kernel
  at the default 48 KB dynamic smem — check the return code. L1/smem
  carveout (`cudaFuncAttributePreferredSharedMemoryCarveout`) trades L1
  for smem; on a bandwidth-starved box, favour smem.

## T23 — Unified memory at 273 GB/s: the GB10 is bandwidth-bound
- **What:** 128 GB LPDDR5X shared with the CPU at ~273 GB/s (vs 7.7 TB/s
  on B200, 3.35 TB/s on H100). Every byte moved costs ~28x more relative
  time than on B200. The CPU and GPU share the pool coherently via
  NVLink-C2C.
- **When:** everything. This is the dominant GB10 performance fact.
- **Pattern:** maximize arithmetic intensity (bigger K-tiles, more reuse),
  minimize traffic (fusion T34, epilogue in smem, no redundant reads),
  prefer `cudaMallocManaged` awareness: on GB10 there is no separate
  VRAM, so "H2D copy" is a coherence operation, not a PCIe transfer —
  pinned+async (T42) still helps, but for different reasons.
- **Pitfalls:** benchmarking on GB10 measures the *memory system*, not
  the kernel's tensor throughput. A kernel that is 90% of cuBLAS on GB10
  may be 40% on B200 and vice versa — always record *which* machine a
  number came from. Do not over-fit tile sizes to GB10's 273 GB/s; the
  sm_90/sm_100 variants need their own tuning (T50).

## T24 — FP4 on GB10 needs sm_121f (family mode)
- **What:** `mma.kind::mxf4.block_scale` (FP4 with block scales) is
  available on sm_121 only under the family target `sm_121f` /
  `compute_121f`. Standard `sm_121` rejects block-scaled MMA.
- **When:** quantized matmul problems where FP4 is allowed.
- **Pitfalls:** building the whole binary for `sm_121f` changes other
  code generation; prefer a separate `sm_121f` object for the FP4 variant
  only. Scales are per-32-element blocks (same as T16).

## T25 — CUTLASS SM120 collectives are the pattern source for GB10
- **What:** CUTLASS has SM120 collectives designed for the consumer
  Blackwell synchronous-MMA pipeline. They are the correct *reference
  shape* for GB10 kernels (TMA load → smem → ldmatrix → mma.sync →
  stmatrix → TMA store), even though CUTLASS itself cannot be shipped in
  a LeetGPU submission.
- **When:** designing any GB10 GEMM/conv/attention kernel.
- **Pattern:** read the CUTLASS SM120 collective's stage counts, tile
  shapes and swizzle modes; reimplement the same schedule hand-rolled.
- **Pitfalls:** do not copy CUTLASS headers into the repo — the
  submission must be self-contained (see header rules).

## T26 — Register spill to shared memory (CUDA 13.0)
- **What:** CUDA 13.0 lets registers spill to **shared memory** instead
  of local (L2) memory — ~10x lower latency. This is automatic in the
  compiler when spilling is unavoidable, but it consumes smem budget.
- **When:** kernels whose accumulator/register footprint slightly exceeds
  the file (large tiles, deep unrolls on sm_121 where accumulators are
  registers, T19).
- **Pattern:** prefer reducing live registers first (`__launch_bounds__`,
  T45; smaller tiles). Treat smem-spill as a safety net, not a design
  point — check with `nvcc --ptxas-options=-v` (spill counts) and `ncu`.
- **Pitfalls:** spill-to-smem competes with T22's 128 KB budget; a kernel
  can pass the register check and fail the smem check.

---

# Part D — General / architecture-independent tricks

These apply on all three targets. The art is knowing which one is the
binding constraint on each arch.

## T27 — Vectorized I/O: float4 / uint4 / 16-byte loads
- **What:** load/store 16 bytes per thread (`float4`, `uint4`,
  `__ldg` of `float4`). One 128-bit load per thread instead of four
  32-bit loads; 4x fewer load instructions and full memory coalescing.
  CUDA 13.0 adds 32-byte-aligned vector types for Blackwell — use
  `__align__(32)` where the arch supports it.
- **When:** every memory-bound kernel (elementwise, reductions, scans,
  transpose, norm). The first optimization for any bandwidth-bound problem.
- **Pattern:** `reinterpret_cast<const float4*>(ptr)[tid]`; handle the
  tail with a scalar cleanup loop. Align base pointers to 16 bytes
  (guaranteed for `cudaMalloc`).
- **Pitfalls:** misaligned `float4` loads fault. Non-multiple-of-4 sizes
  need a tail path — a wrong tail is the most common correctness bug in
  LeetGPU-style problems. `__ldg` is read-only; never use for data that
  is written by the same kernel.

## T28 — Shared-memory swizzling: kill bank conflicts
- **What:** XOR-swizzle smem indices so that threads in a warp hit
  different banks: `swizzled_col = col ^ ((row >> 3) & 7)` (or CUTLASS
  `Swizzle<3,4,3>` for 128B swizzle). 32 banks x 4 bytes; a 32-thread warp
  reading one column of a row-major FP32 tile hits the same bank 32 times
  without swizzle (32-way conflict = 32x slower).
- **When:** any smem staging (GEMM A/B tiles, transpose, conv, FFT).
  Mandatory for WGMMA/tcgen05 operand layouts, which have their own
  swizzle modes — match the swizzle in the TMA descriptor to the MMA
  descriptor.
- **Pattern:** store swizzled, load swizzled (same function both sides);
  for `ldmatrix`, use the hardware swizzle modes (128B/64B/32B).
- **Pitfalls:** swizzle must be an involution (apply twice = identity) or
  loads read the wrong element. For TMA, the swizzle is declared in the
  tensor map — a mismatch between TMA swizzle and MMA swizzle corrupts
  data silently.

## T29 — Occupancy: enough warps to hide latency
- **What:** occupancy = active warps / max warps per SM (64 on sm_90/
  sm_100, 48 on sm_121). Latency hiding needs enough resident warps;
  but max occupancy is not max performance for compute-bound kernels
  (they want registers/smem per warp instead).
- **When:** memory-bound kernels want high occupancy (small tiles, low
  regs); compute-bound kernels trade occupancy for tile size.
- **Pattern:** `cudaOccupancyMaxActiveBlocksPerMultiprocessor` to measure;
  `__launch_bounds__(BLOCK, MIN_BLOCKS)` to force the compiler's
  register budget (T45). Sweep block size (128/256/512) per problem.
- **Pitfalls:** chasing 100% occupancy on a GEMM usually loses. The
  right target is "enough warps to saturate the bottleneck" — measure
  with `ncu`, do not guess.

## T30 — Multi-stage software pipelining / double buffering
- **What:** while the math units consume stage `i`, the load units fill
  stage `i+1`. `cp.async` (T47) or TMA (T02) + `mbarrier` (T03) are the
  mechanisms; the *idea* is arch-independent. 2 stages = double buffer;
  3–5 stages for GEMM on sm_90/sm_100; 2–3 on sm_121 (T22).
- **When:** any loop over K / sequence / tiles.
- **Pattern:** prologue loads stages 0..N-2; main loop: wait stage,
  compute, issue load for stage+N; epilogue drains. Unroll the K-loop by
  the stage count.
- **Pitfalls:** stage count x tile size must fit smem (T22). Too many
  stages wastes smem that could hold a bigger tile. Pipeline drain at
  the tail costs a full stage of latency — persistent kernels (T31)
  amortize it.

## T31 — Persistent kernels: one launch, many tiles
- **What:** launch exactly #SMs CTAs; each CTA loops over a work queue
  (atomic counter) pulling tiles until none remain. Avoids per-tile
  launch/tail overhead and keeps pipeline state warm across tiles.
- **When:** GEMMs/convs with many tiles, especially small tiles where
  launch overhead matters; stream-K (T33) builds on this.
- **Pattern:** `__device__ int work_counter;` + `atomicAdd` to claim the
  next tile index; `grid.sync()`-free (no cooperative launch needed for
  a simple counter). Combine with tile swizzling (T46) for L2 locality.
- **Pitfalls:** the atomic counter is a serialization point — use one
  atomic per *group* of tiles, or a ticket per CTA. A persistent kernel
  that deadlocks on a `__syncthreads` across a work boundary is a classic
  bug: never synchronize across tile iterations except within the CTA.

## T32 — Split-K: parallelize a skinny K
- **What:** split the K dimension across G CTAs, each computing a partial
  sum, then reduce the G partials (second kernel, atomics, or a fixup
  pass). Trades extra output traffic for parallelism.
- **When:** skinny GEMMs (small M/N, large K), reductions with large K,
  any problem where the natural grid is too small to fill the GPU
  (GB10 has only 48 SMs — split-K matters *more* here).
- **Pattern:** `split_k = ceil(needed_ctas / natural_ctas)`; partials to
  workspace `[G, M, N]`; reduction kernel or `atomicAdd` to C.
  Deterministic reduction (fixed order) if the problem needs bit-exact
  reproducibility — LeetGPU tolerance is 1e-5, so atomic order is usually
  fine, but verify.
- **Pitfalls:** the reduction pass can cost more than the split saves if
  G is large. `atomicAdd` to FP32 C from many CTAs is slow and
  non-deterministic in low bits — prefer a tree reduction for large G.

## T33 — Stream-K: split-K without the fixup kernel
- **What:** decompose work into fixed-size K-chunks ("stream-K units")
  and assign them to CTAs so every CTA gets equal work, even when the
  tile grid does not divide evenly. The CTA that finishes a tile's last
  chunk owns the epilogue; earlier chunks write partials to workspace.
  (CUTLASS stream-K scheduler; the H100 course notes describe the work
  unit as `{M_idx, N_idx, L_idx, K_idx, k_tile_count}`.)
- **When:** GEMMs with awkward shapes (odd M/N/K), grouped GEMM, conv
  stream-K (CUTLASS 4.3 added sm_100 conv stream-K).
- **Pattern:** compute total K-chunks = tiles * k_tiles_per_tile; chunk
  id → (tile, k-range) mapping; first chunk initializes workspace,
  middle chunks reduce into it, last chunk does fixup + epilogue.
- **Pitfalls:** the workspace reduction needs a deterministic owner rule
  (the "final split owns the epilogue" predicate). More complex than
  split-K; only worth it when the tail effect is measured, not assumed.

## T34 — Fusion: one kernel instead of two or three
- **What:** fuse the producer and consumer (GEMM+ bias+activation,
  norm+matmul, attention scores+softmax+PV) into a single kernel so
  intermediates never touch global memory.
- **When:** almost every LeetGPU problem that is a chain of ops
  (RMSNorm+linear, attention, MLP blocks, layernorm+GELU). This is the
  highest-value general trick on the bandwidth-starved GB10 (T23).
- **Pattern:** keep the intermediate in smem/registers between the fused
  stages; use the epilogue (T35) for the pointwise tail.
- **Pitfalls:** fusion increases register/smem pressure — a fused kernel
  that spills is slower than two unfused kernels. Fuse only while the
  intermediate fits on-chip. For attention, the fusion *is* FlashAttention
  (T36); do not materialize the NxN score matrix, ever.

## T35 — Epilogue tricks: scale/bias/activation in the store path
- **What:** do the pointwise tail (scale, bias add, GELU/SiLU/ReLU, cast
  to output dtype) while the accumulator is still in registers/TMEM,
  using vectorized stores. `stmatrix` to smem then TMA store (T10), or
  direct vectorized global stores.
- **When:** every GEMM/attention/linear kernel.
- **Pattern:** one thread owns a fragment of the accumulator; apply the
  epilogue math in registers; store `float4`. For FP16/BF16 output,
  pack pairs with `__float22half2_rn` before storing.
- **Pitfalls:** `__expf`/`tanhf` approximations (T43) in the epilogue
  must still meet 1e-5. A separate epilogue kernel pass over C costs a
  full extra read+write of the output — the most common beginner loss.

## T36 — Online softmax (FlashAttention): never materialize NxN
- **What:** the FlashAttention algorithm: process K/V in blocks, keep a
  running max `m` and running sum `l`, rescale the accumulator
  (`acc *= exp(m_old - m_new)`) per block. Memory O(N*d), not O(N^2).
  Numerically stable by construction.
- **When:** attention, softmax-attention, grouped-query attention, any
  softmax over a long axis.
- **Pattern:** per query-block: load K_j/V_j (TMA), S = Q*K_j^T (WGMMA/
  tcgen05/mma.sync), m_new = max(m, rowmax(S)), P = exp(S - m_new),
  l = l*exp(m-m_new) + rowsum(P), acc = acc*exp(m-m_new) + P*V_j.
  Final: O = acc / l.
- **Pitfalls:** the rescale factor must use the *same* max update as the
  exp argument or results drift. Use `__expf` only if tolerance allows
  (usually yes at 1e-5 for exp of bounded values — verify per problem).
  The causal mask is applied to S before the rowmax, not after.

## T37 — Warp-shuffle reduction: no smem, no sync
- **What:** `__shfl_down_sync(mask, val, offset)` reduces within a warp
  in 5 steps (log2(32)) with zero smem and zero `__syncthreads`.
  `__reduce_add_sync` (sm_80+) does it in one instruction for integers.
- **When:** reductions, dot products, norms, top-k partials, softmax
  rowmax/rowsum (T36) — any intra-warp combine.
- **Pattern:** butterfly shuffle down 16,8,4,2,1; lane 0 holds the
  result; then one atomic or smem exchange across warps.
- **Pitfalls:** all 32 lanes must participate (converged) or the shuffle
  is undefined. For a *block* reduction, shuffle within warps then a
  tiny smem exchange across warps — do not shuffle across warps.

## T38 — Decoupled look-back scan: single-pass prefix sum
- **What:** the fastest scan pattern: each block computes its local scan,
  publishes its aggregate with a state flag (invalid/partial/ready) via
  atomics, and later blocks "look back" and add preceding aggregates.
  One pass, no second kernel. (CUB's `DeviceScan` uses this.)
- **When:** prefix sums, segmented scans, stream compaction, radix sort
  passes.
- **Pattern:** `atomicAdd` a ticket to get block order; publish
  `(aggregate, status)` in global memory with `__threadfence()` before
  setting status; spinning readers use `volatile` / `atomic` loads.
- **Pitfalls:** spinning without backoff wastes bandwidth; status flags
  must be written with release semantics (`fence.acq_rel` / `__threadfence`)
  or later blocks read stale aggregates. Deadlock if the launch order is
  not the ticket order — always use the atomic ticket, never `blockIdx`.

## T39 — Low-precision dtypes: FP16 / BF16 / FP8 / FP4
- **What:** tensor cores run 2x faster on FP16/BF16 than TF32, 2x again
  on FP8, 2x again on FP4 (sm_100). Use the narrowest dtype the
  problem's tolerance allows. BF16 has FP32's range (8 exponent bits) and
  is the safe default; FP16 has more mantissa but narrow range.
- **When:** GEMM, attention, conv, quantized matmul. LeetGPU FP32
  problems usually do NOT allow dtype substitution — read the spec:
  if inputs are FP32 and tolerance is 1e-5, the *math* must be FP32 or
  TF32-with-FP32-accumulate at worst; use tensor cores via TF32
  (`mma.sync.m16n8k8.tf32`) or split-FP32 tricks.
- **Pattern:** `__float2half_rn`, `__float2bfloat16_rn`, `__nv_fp8_e4m3`
  conversions at the load boundary; accumulate FP32 always.
- **Pitfalls:** TF32 has 10 mantissa bits — error ~1e-3 relative, which
  FAILS a 1e-5 check. Never use TF32 for FP32-accuracy problems unless
  you verify error empirically. BF16 inputs with FP32 accumulate are
  usually fine for 1e-5 only if the inputs are exactly representable —
  verify, do not assume.

## T40 — Read-only cache + L2 policy: keep hot data resident
- **What:** `__ldg` / `__ldcs` (streaming, evict-first) / `__ldlu`
  (last-use) / `__ldcv` (volatile) intrinsics and `cuda::access_property`
  control cache behaviour. L2 access-policy window
  (`cudaStreamSetAttribute` + `cudaStreamAttributeAccessPolicyWindow`)
  pins a range in L2 (persisting L2, up to 75% of L2 on sm_90/sm_100).
- **When:** weights reused across many CTAs (persisting L2), streaming
  data read once (`__ldcs`), data read many times (`__ldg` / default).
- **Pattern:** `cudaStreamSetAttribute(stream,
  cudaStreamAttributeAccessPolicyWindow, &attr)` with `hitRatio` and
  `hitProp = cudaAccessPropertyPersisting`.
- **Pitfalls:** persisting L2 only helps if the working set fits the
  persisting fraction; oversubscribing it evicts everything. On GB10 the
  L2/SLC is small and shared with the CPU — persisting windows are
  usually not worth it here.

## T41 — Grid-stride loops: one kernel, any size
- **What:** `for (i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i +=
  gridDim.x*blockDim.x)`. Decouples launch config from problem size.
- **When:** elementwise, reductions, scans, any 1D problem; also the
  fallback path for irregular sizes in tiled kernels.
- **Pattern:** combine with float4 (T27) by striding in units of 4.
- **Pitfalls:** grid-stride with a *fixed* grid (e.g. #SMs) is the basis
  of persistent kernels (T31) — do not confuse "loop over the whole
  array" with "claim tiles from a queue".

## T42 — Pinned memory + async transfers: hide H2D/D2H
- **What:** `cudaHostAlloc` / `cudaMallocHost` pinned buffers +
  `cudaMemcpyAsync` on a stream overlap copies with compute. On GB10
  (unified memory) there is no PCIe copy, but pinned+async still avoids
  page-fault stalls on first touch.
- **When:** any kernel with host-side input/output; the LeetGPU harness
  mostly measures kernel time, so this matters for end-to-end runs, not
  the kernel benchmark.
- **Pitfalls:** pinned memory is a scarce host resource — do not pin
  gigabytes. `cudaMemcpyAsync` on the default stream is synchronous.

## T43 — Fast math: know the error budget
- **What:** `--use_fast_math` enables `__expf`, `__logf`, `__fdividef`,
  approximate `tanhf`, flush-to-zero. 2–10x faster transcendentals.
- **When:** softmax/exp-heavy kernels (T36), GELU (tanh approx), any
  kernel where the spec tolerance (1e-5) is comfortably above the fast-
  math error (~1e-6 relative for `__expf` in normal ranges, worse for
  `__logf` near 0 and division by small numbers).
- **Pitfalls:** fast `tanh` and `exp` have larger error at extremes;
  `__fdividef` is wrong by up to 2 ulp. Always benchmark accuracy
  against the reference implementation before committing a fast-math
  variant — the harness tolerance check is the gate, not your intuition.
  Never use fast math for the *reduction* of a sum (error compounds).

## T44 — Atomics: red (fire-and-forget) vs atomicRMW
- **What:** `red.global.add` (via `atomicAdd` on sm_90+ compiled to
  `RED` when the return value is unused) does not return the old value
  and is much faster than `atom.global.add`. Use for histograms,
  partial-sum accumulation, counters.
- **When:** histograms, split-K partials (T32), work counters (T31),
  BFS frontiers.
- **Pattern:** plain `atomicAdd(&x, v)` with the result discarded
  compiles to `RED` — check SASS. For contended atomics, use
  warp-aggregated atomics: one lane per warp does the atomic after a
  shuffle reduction (T37).
- **Pitfalls:** FP32 `atomicAdd` is non-deterministic in low bits —
  fine for 1e-5 tolerance, fatal for bit-exact checks. Contended atomics
  on the same address serialize; privatize per-block then reduce.

## T45 — __launch_bounds__ and maxnreg: tell the compiler your budget
- **What:** `__launch_bounds__(BLOCK, MIN_BLOCKS)` caps registers per
  thread so the compiler spills *predictably* instead of silently; the
  `maxnreg` kernel launch attribute caps registers per kernel.
- **When:** every kernel, once the tile/block shape is chosen. This is
  how you hold occupancy (T29) while keeping the compiler from
  over-allocating registers for a big unrolled loop.
- **Pattern:** `__global__ void __launch_bounds__(256, 4) kernel(...)`.
  Check with `nvcc --ptxas-options=-v`: registers/thread, spills.
- **Pitfalls:** too tight a bound forces spills (worse than lower
  occupancy). The bound is a *maximum*, not a target — the compiler may
  use fewer. Re-tune after any structural change.

## T46 — Tile swizzling / rasterization: L2 locality
- **What:** order the CTA tile grid so that CTAs running concurrently
  share data in L2 — e.g. group tiles in 8-wide strips along M ("swizzle
  the tile scheduler") so neighbouring CTAs reuse the same B tiles.
  CUTLASS `RasterAlongN` / swizzled tile schedulers; the H100 course
  notes call this "grouping" on top of Stream-K.
- **When:** GEMM/conv where the working set exceeds L2 (always, except
  tiny problems). Worth 10–30% on large GEMMs.
- **Pattern:** `tile_id → (group, within-group)` remapping with a
  group size tuned to L2 capacity (H100 50 MB, B200 126 MB, GB10 ~16 MB
  SLC — group size must be much smaller on GB10).
- **Pitfalls:** swizzling changes which CTAs run concurrently; with
  persistent kernels (T31) the mapping must be applied to the *work
  queue order*, not the block index.

## T47 — cp.async: the pre-TMA async copy (fallback path)
- **What:** `cp.async.cg.shared.global [dst], [src], 16;` (Ampere+)
  copies 16 bytes global→smem without occupying a register, with
  `cp.async.commit_group` / `wait_group`. `__pipeline_memcpy_async` or
  `cuda::memcpy_async` in C++.
- **When:** the sm_121 fallback when TMA is awkward (irregular shapes,
  gather patterns TMA cannot express), and any kernel where TMA's
  tensor-map setup costs more than it saves.
- **Pattern:** issue 4/8/16-byte `cp.async` per thread, commit per stage,
  `wait_group N` to keep N stages in flight.
- **Pitfalls:** `cp.async` is *not* TMA — it still costs issue slots
  (one per 16 bytes per thread). `cp.async.bulk` is TMA (T02). Do not
  mix `cp.async` groups with `__syncthreads` carelessly — a
  `cp.async.wait_group 0` is required before consuming the data.

## T48 — fence.proxy.async: make async-proxy writes visible
- **What:** TMA and WGMMA/tcgen05 access smem through the *async proxy*,
  while normal threads use the *generic proxy*. `fence.proxy.async.
  shared::cta` (or `cutlass::arch::fence_barrier_init` /
  `fence.proxy.async::shared::cta`) makes generic-proxy writes visible
  to the async proxy and vice versa.
- **When:** after writing a tensor map or smem data that TMA/WGMMA will
  read; after `tcgen05` writes TMEM that generic-proxy code will read.
- **Pitfalls:** missing the fence is the classic silent-corruption bug —
  data looks right in a debugger and wrong at speed. The fence must be
  issued by the threads that wrote the data, before the mbarrier arrive
  that releases consumers.

## T49 — elect.sync: one thread issues, the rest wait
- **What:** `elect.sync` picks one thread (usually lane 0) to issue
  TMA/tcgen05/`setmaxnreg` while the rest of the warp proceeds. PTX:
  `elect.sync _ , %pred;` or CUTLASS `cutlass::arch::elect_one_warp()`.
- **When:** every TMA issue (T02/T14), every tcgen05 issue (T11), and
  any single-thread operation in a warp-specialized kernel (T04).
- **Pitfalls:** the electing predicate must be uniform across the warp
  or the warp diverges. The non-elected threads must not touch the
  issued operation's completion state until the mbarrier fires.

## T50 — Verify with SASS + ncu, not with intuition
- **What:** the only way to know a trick landed: `cuobjdump -sass` to
  confirm the instruction (WGMMA / tcgen05 / mma.sync / TMA / RED), and
  `ncu` (Nsight Compute) for the bottleneck (tensor pipe vs memory vs
  occupancy vs latency). `nvcc --ptxas-options=-v` for regs/spills.
- **When:** after every variant, before committing. The repo's rule is
  per-variant benchmarking with numbers in the transcript.
- **Pattern:** `cuobjdump --dump-sass build/kernel.o | grep -c wgmma`
  (or `tcgen05`, `mma.sync`, `cp.async.bulk`); `ncu --set full -o
  profile ./test`; record TFLOPS / GB/s / % of peak in the problem's
  notes and in PERFORMANCE.md.
- **Pitfalls:** SASS shows what the compiler emitted, not what the
  hardware did — a `wgmma` in SASS that never issues (wrong predicate)
  looks fast in the dump and slow on the box. Always pair SASS with a
  timed run.

## T51 — STANDING RULE: use ALL low-precision techniques on quantized-by-design problems
- **What:** on every problem whose statement defines quantized inputs
  (fp4-matmul, fp8-block-scaled-gemm, int8-quantized-matmul,
  int8-kv-cache-attention, rmsnorm-w8a8-linear, turboquant-attention,
  int4-matmul, weight-dequantization, and any others of that family), use
  ALL applicable low-precision techniques, not just one: FP4/FP8/INT8
  tensor-core paths, block scaling, dequant fusion, whatever the hardware
  offers per architecture (sm_90 WGMMA fp8, sm_100 tcgen05 fp8/fp4,
  sm_121 mma.sync/supermma fp8/fp4).
- **Why (user order, 2026-11-30):** "just do all these tricks. Whatever you
  can — the problem is quantized. You can use all the fancy stuff ... that
  operate with lower precision numbers." The problem's quantized format IS
  the accuracy contract; there is no fp64 reference to protect beyond the
  stated tolerance.
- **The individual techniques already exist here:** T08 (FP8 WGMMA), T16
  (NVFP4/FP6/MX block scaling), T24 (FP4 on GB10 sm_121f), T39
  (low-precision dtypes). This rule is the standing instruction to apply
  ALL of them together on quantized problems.
- **Boundary:** non-quantized FP32 problems keep the standing rule — low
  precision inside is fine ONLY if the final result meets the FP32
  tolerance (e.g. T52).

## T52 — Split-precision recovery: multi-pass low-precision accumulation that recovers FP32 accuracy
- **What:** when a tensor-core input format is too coarse for the problem's
  tolerance, run the GEMM as several low-precision passes whose SUM has
  fp32-class accuracy. Canonical form (3xTF32, Ootamo & Yokota): split
  each input `x` into `hi = tf32(x)` and `lo = x - hi` (both tf32-roundable),
  then compute `C = Ah·Bh + Ah·Bl + Al·Bh` — three tf32 tensor-core GEMMs
  whose total per-product error is ~2^-21 relative instead of tf32's 2^-11.
- **When:** FP32 problems where plain TF32 fails the tolerance (measured on
  this repo: matrix-multiplication sm_90/sm_100/sm_121, atol=rtol=1e-4;
  plain tf32 ~1e-3, 3xTF32 passes the harness). NOT a substitute for the
  fp32 CUDA-core path when the 3-pass cost exceeds the fp32 regblock time
  (measured on GB10: raw mma.sync 3xTF32 44.2 ms / 9.33 TFLOPS beats the
  fp32 regblock's 68.4 ms / 6.03 TFLOPS at 8192x6144x4096 — keep the
  faster; on shapes where it loses, keep fp32).
- **Per-arch paths:** sm_121: raw `mma.sync.aligned.m16n8k8.row.col.f32.
  tf32.tf32.f32` (fastest); sm_90/sm_100: the WMMA tf32 fragment API
  (raw mma.sync tf32 PTX is REJECTED by ptxas for the sm_90 target under
  CUDA 13.0 — verified 2026-12-01; WMMA compiles on both and lowers to the
  supported instruction). WGMMA/tcgen05 would be the ideal carriers but are
  not compilable on this toolchain (verified 2026-11-29 / 2026-12-01).
- **Implementation traps (all measured on this repo):**
  - the hi split needs the `.b32` register form:
    `{ .reg .b32 t; cvt.rna.tf32.f32 t, %1; mov.b32 %0, t; }` — a bare
    float-register `cvt` fails with "arguments mismatch" on sm_90/sm_100.
  - the correction passes must accumulate in their OWN registers per
    k-block and merge ONCE after the k-block loop — merging per k8-chunk
    double-counts (measured: uniform-K test off by exactly one correction).
  - fragment layouts for m16n8k8 tf32: a0=(g,t) a1=(g+8,t) a2=(g,t+4)
    a3=(g+8,t+4); b0=(t,g) b1=(t+4,g); c regs {0,1}=row g cols t*2,t*2+1,
    {2,3}=row g+8. Verify with delta probes (single-1 A and B), not with
    uniform data — uniform values hide row/col swaps.
  - accuracy is data-dependent: uniform-input microtests pass at 1e-6 while
    cancelling random dots hit 1e-2 — always verify against fp64 on random
    data at the real K before trusting a split scheme.
- **Numbers (GB10, 8192x6144x4096):** fp32 regblock 68.4 ms / 6.03 TFLOPS;
  3xTF32 raw mma.sync 44.2 ms / 9.33 TFLOPS (1.55x, harness PASS);
  3xTF32 WMMA BK=16 63.2 ms / 6.53 TFLOPS (the fragment API costs 1.4x).

## T53 — Split-K: split the inner dimension across extra blocks
- **What:** when the tile grid doesn't fill all SMs (wave quantization),
  partition the K (inner/contraction) dimension across SK blocks; each
  computes a partial dot and a reduction (second kernel over a workspace,
  or fp32 atomicAdd into C) produces the final output.
- **When:** output-tile count < 2 waves of SMs and K is long (e.g.
  1024^3 GEMM: 256 tiles on 48 SMs = 5.3 waves of underused SMs; split-K 2
  doubles the tiles). NOT when the grid already saturates — the reduction
  pass costs bandwidth.
- **How:** workspace of SK partials per output element (fp32), partial
  kernel writes `ws[sk][elem]`, reduce kernel sums + epilogue. Or
  `atomicAdd(&C[elem], partial)` with C pre-zeroed (fewer launches, atomic
  contention at SK > 8).
- **Arch:** all (sm_90/sm_100/sm_121). cuBLAS uses split-K constantly.

## T54 — Stream-K: work-centric inner-loop partitioning
- **What:** persistent kernel + tile scheduler: launch exactly as many
  blocks as SMs (or 2x), hand each block an even SHARE of total inner-loop
  iterations across tiles (some tiles are started by one block and finished
  by another via workspace/semaphore fixup). Near-perfect utilization for
  ANY shape — no wave quantization at all.
- **When:** cuBLAS's default for awkward shapes; use when both plain and
  split-K quantize (e.g. 1024^3, or M,N not multiples of the tile).
- **How:** compute total inner iters = num_tiles * k_iters; block b owns
  iters [b*total/nblocks, ...); tile boundaries crossed mid-iteration need
  partial accumulate + flag/counter fixup by the next owner.
- **Arch:** all. Complexity is the cost — only when split-K measured
  insufficient.

## T55 — Heuristic algo picker: per-shape kernel selection
- **What:** build multiple kernel variants (tile sizes, split-K factors,
  epilogues) and select the best per input shape at solve() time, like
  cuBLAS's ensemble of 20+ algorithms. Record the winning config per shape
  in the transcript.
- **When:** shapes vary widely across harness cases (tiny examples vs the
  perf shape) — a 256x128 tile wins the perf shape but wastes the 2x2
  example. select: `if (M*N*K >= BIG) kernel_big<<<...>>> else kernel_small<<<...>>>`.
- **How:** tune offline per shape, hardcode the thresholds. The selection
  is runtime branching on shape — NOT __CUDA_ARCH__ (that stays banned).
- **Arch:** all.

## T56 — Epilogue fusion: fold the final step into the GEMM's store
- **What:** bias add, activation, scaling, dtype conversion — compute them
  in the GEMM's store path instead of a separate memory pass. Saves a full
  read+write of the output tensor.
- **When:** any GEMM-like problem whose output needs post-processing
  (linear+gelu, linear+bias, fp16 output conversion, loss kernels reading
  the GEMM result). Never fuse what needs cross-tile information
  (row softmax over the whole row is NOT an epilogue unless tiles span it).
- **How:** in the store loop: `C[i] = act(alpha*acc + bias[n])`. For
  split-K, fuse into the reduce kernel instead.
- **Arch:** all.

## T57 — Threadblock swizzling / clusters for L2 reuse
- **What:** reorder block scheduling so tiles sharing operands land on SMs
  sharing L2: grouped/swizzled grid mapping (`bid = swizzle(blockIdx)`) or
  sm_90 clusters + DSMEM. cuBLAS/CUTLASS default.
- **When:** shapes where operand traffic exceeds L2 (large K, wide N) —
  measure DRAM bytes with ncu before/after; if the working set already
  fits L2, no win.
- **How (swizzle):** `group = 8; bid_x = (bx/ group) + ...` — remap the
  linear blockIdx into row-major bands so consecutive SMs work on the same
  A-panel. **How (clusters):** `cudaLaunchKernelEx` with cluster dims on
  sm_90; sm_100 keeps them; sm_121 (GB10) has NO clusters — use the
  swizzle-only form there.
- **Arch:** swizzle all; clusters sm_90/sm_100 only.

## T58 — Tensor-core micro-kernels: use the densest MMA per arch
- **What:** the MMA path must use the widest tensor-core instruction the
  arch+toolchain support: sm_90 WGMMA (when compilable), sm_100
  tcgen05/TMEM, sm_121 mma.sync/supermma — and the correct operand
  precision (fp8/fp4 on quantized problems per T51, tf32-split per T52 for
  fp32-at-tolerance).
- **When:** every GEMM-shaped problem. Check with `cuobjdump -sass | grep
  QMMA/HMMA/WGMMA` that the dense instruction actually landed (T50).
- **Toolchain walls verified on this repo (2026-11-29/12-01):** CUDA 13.0
  ptxas rejects wgmma (sm_90), tcgen05 (sm_100a); raw mma.sync tf32 PTX is
  rejected for the sm_90 target (use the WMMA tf32 API there). GB10
  (sm_121) accepts raw mma.sync e4m3 (QMMA.16832 in SASS).
- **GB10 QMMA hazard (measured 2026-12-01):** QMMA accumulator reads by
  FFMA consumers can return stale data nondeterministically at -O2 when
  global loads intervene between the last QMMA and the read (descheduling
  loses the write-back). Mitigation: hoist all global loads BEFORE the
  mma loop (kept the fp8 attempt's 1-block cases correct; with concurrent
  blocks the hazard persists — the fp8-block-scaled mma path was rejected
  on this; see its transcript round).
- **Arch:** all; per-arch instruction selection at build time.

## T59 — Bulk + tail vectorization: never all-or-nothing
- **What:** ALWAYS run the vectorized (float4/float2/half2) path over the
  first N/4*4 elements, and handle the remaining <4 elements separately.
  NEVER gate vectorization on `N % 4 == 0` (the all-or-nothing pattern —
  one leftover element downgrades the whole array to scalar).
- **1-D arrays:** `N4 = N/4`; bulk kernel over N4*4 elements always; the
  <4-element tail goes to a tiny GPU kernel (dot_tail_kernel /
  sumsq_tail_kernel pattern — a handful of threads, one launch) when the
  data lives only on the device. A CPU tail is allowed ONLY for 1-D data
  already staged on the host, and it must overlap the kernel: launch the
  GPU kernel (async), compute the ≤3 tail elements on the host WHILE the
  kernel runs, issue the tiny H2D tail copy on the same stream, then ONE
  synchronize at the end. Never kernel→sync→CPU-tail→copy→sync (two
  serialized rounds).
- **2-D+ structures:** NO separate tail kernel, NO whole-kernel branch.
  Each thread/block tests whether its tile is clean interior (vectorized
  loads) or a thin remainder edge strip (scalar loads for those elements
  only), in the SAME launch — the edge is handled by the threads that own
  it. Generalization: the remainder is always handled by the smallest
  possible unit, never by downgrading the whole problem.
- **When:** every elementwise/reduction/stencil problem with arbitrary N.
  Sweep the repo for `if (N % 4 == 0)`-style gates and convert each to
  bulk+tail (leaky-relu was the found example).
- **Arch:** all (CUDA + the same pattern in Triton masks, PyTorch slicing,
  Mojo SIMD widths).

---

# Part E — Per-problem-type applicability

| Problem family | First tricks to reach for | Notes |
|---|---|---|
| GEMM / batched / grouped GEMM | T01/T11/T19 (arch MMA) + T02/T14 + T03 + T04 + T31/T33 + T46 + T35 + T53/T54/T55/T56/T57/T58 | The full stack — incl. split-K/stream-K/per-shape pick/epilogue fusion/L2 swizzle/densest MMA. Tile 128x128 (sm_90/100) / 64x128 (sm_121). |
| FP16/BF16/FP8/INT8/INT4 matmul | T08/T16/T24 + T39 | Mind the dtype-accuracy rule (T39). Quantized-by-design: apply ALL of them (T51). |
| FP32 GEMM at tight tolerance | T52 + arch MMA | Split-precision recovery before giving up on tensor cores. |
| Attention / GQA / causal / sliding-window | T36 + T02/T14 (K/V multicast T07) + T01/T11/T19 + T04 | Never materialize NxN. Causal mask before rowmax. |
| Softmax / RMSNorm / LayerNorm | T37 + T27 + T41 + T34 | One warp/block per row; vectorized loads; online two-pass. |
| Reductions / dot / MSE / cross-entropy | T37 + T27 + T32 + T44 | Warp-shuffle then smem; split-K if K is huge. |
| Prefix sum / scan / stream compaction | T38 + T27 | Decoupled look-back; segment flags for segmented scan. |
| 2D/3D conv | T02/T14 + T01/T11/T19 (im2col→GEMM) or direct conv with smem halos | Direct conv wins for small kernels; im2col for 1x1/large. |
| Sorting / radix sort / top-K | T38 + T37 + T44 | Radix: histogram (T44) → scan (T38) → scatter. Top-K: warp-select then merge. |
| FFT | T28 (twiddles in smem) + T27 + T30 | Stockham autosort; precompute twiddles once. |
| Histogram / count | T44 (warp-aggregated atomics) + T27 | Privatize per-block, then reduce. |
| Elementwise / activation / clip / interleave | T27 + T41 + T43 | Bandwidth-bound; float4 is usually the whole win. |
| MoE gating / dispatch / Paged KV attention | T02/T14 + T06/T07 + T34 | Routing is index math; the GEMM is the cost. |
| SSM selective scan / linear recurrence | T38-style scan + T34 | Associative scan; chunk + combine. |
| Optimizers (AdamW, Muon) | T27 + T41 + T34 | Memory-bound; fuse the whole update; one thread per parameter. |
| Sampling (top-p / min-p / beam) | T36-style online + T37 | Sort-free selection where possible; radix select for top-K. |
| BFS / connected components / N-body | T44 + T41 + T46 | Frontier atomics; tile N-body for reuse (T28 smem). |
| K-means / nearest neighbour | T27 + T46 + T19/T01 | Distance via GEMM-like tiling; avoid sqrt until the end. |

---

# Part F — How to apply a trick in this repo (checklist)

1. **Pick the arch path first.** Write the sm_121 path (runs here) and the
   sm_90 / sm_100 paths behind `#if __CUDA_ARCH__` guards. Never write a
   trick that only exists on one arch without a fallback for the others.
2. **Baseline first.** Implement the naive version, benchmark it, record the
   number. Then apply one trick at a time, re-benchmarking each.
3. **Prove the instruction landed** (T50): SASS grep + timed run.
4. **Check accuracy** against the reference after every trick (the harness
   tolerance is the gate, especially for T08/T16/T39/T43).
5. **Record per-variant numbers** in the problem notes / PERFORMANCE.md:
   variant, arch, TFLOPS or GB/s, % of peak. The transcript documents every
   variant tried, even ties.
6. **Commit per problem** with the verified variant; the progress table
   records GB10 runtime, sm_90 build, sm_100 build.

---

# Sources

- NVIDIA CUDA GPUs / compute capability table —
  https://developer.nvidia.com/cuda/gpus
- NVIDIA Blackwell Tuning Guide (sm_100: tcgen05, TMEM, CLC, 2-SM MMA,
  performance progression naive→98% cuBLAS) —
  https://github.com/minho-fan/kernel-opt-agent/blob/HEAD/skills/kernel-KBS/store/docs/sources/docs/nvidia-blackwell-tuning-guide.md
- Ferret Blackwell B200 deep-dive (TMEM layout, tcgen05 instruction table,
  sm_100 vs sm_120) —
  https://github.com/xinhaoc/ferret/blob/HEAD/docs/architecture/blackwell-b200.md
- Blackwell sm_100 optimization guide (TMA v2, TMEM, Hopper comparison) —
  https://github.com/stone749990226/gpu-program-reference/blob/HEAD/references/cuda-cpp/sm100-optimization-guide.md
- tcgen05 + TMA notes (single-thread issue, TMEM addressing, idesc) —
  https://deependujha.github.io/red-arrow/cuda/09-ptx/07-ptx-tcgen-tma/
- backend.ai, "Is DGX Spark Actually Blackwell?" (sm_100 vs sm_12x table) —
  https://www.backend.ai/blog/engineering/2026-02-is-dgx-spark-actually-a-blackwell
- robertz.co, "Blackwell four ways: RTX 5090, DGX Spark GB10, B200, B300" —
  https://robertz.co/feeds/hardware/blackwell-rtx-5090-gb10-b200-b300/
- cuBLASDx supermma API card (consumer Blackwell = mma.sync only) —
  https://docs.nvidia.com/cuda/cublasdx/performance_guide_api_supermma.html
- spark-vllm-mxfp4 SM121 technical guide (1x1x1 cluster, no DSMEM, TMA no
  multicast, sm_121f for mxf4) — via DeepWiki
  https://deepwiki.com/christopherowen/spark-vllm-mxfp4-docker/2.1-sm121-(blackwellgb10)-hardware-architecture
- Croqtile Hopper GEMM worklog (naive 0.38 → TMA+WGMMA 284 → tuned 490
  TFLOPS, 109.5% cuBLAS) —
  https://github.com/lancerlab/croqtile-tutorial/blob/HEAD/optimization/dense-gemm-fp16-from-naive.md
- FlashAttention Hopper optimizations (TMA, GMMA SS/RS, warp specialization,
  register budgets, TMA multicast for K/V) — DeepWiki Dao-AILab/flash-attention
- H100 CUDA course, Lesson 8 (setmaxnreg, circular buffers, persistent
  tiles, Stream-K work units) — https://cudacourseh100.github.io/pages/lesson-8.html
- CUTLASS Hopper GEMM part 2 (cooperative vs ping-pong, 40/232 register
  split, clusters + TMA multicast) —
  https://monishver11.github.io/blog/2026/cutlass-hopper-gemm-2/
- CUTLASS 4.3.4 changelog (PDL support, sm_100 persistent GEMM, conv
  stream-K, overlapping accumulator) —
  https://docs.nvidia.com/cutlass/4.3.4/CHANGELOG.html
- NVIDIA cuDNN Fp8ProjectionDecode (split-K + DSMEM reduction + PDL shape) —
  https://docs.nvidia.com/cudnn/operations/Matmul/gemm_fusions/fp8_projection_decode
- CUDA Features Archive 13.1 (CUDA 13.0: sm_121 support, 32-byte vector
  alignment, register spill to shared memory, Turing floor) —
  https://docs.nvidia.com/cuda/archive/13.1.2/cuda-features-archive/index.html
- CUDA 13.2 DGX Spark impact (cuBLASLt NVFP4/MXFP8 on GB10, CUDA Tile on
  sm_120/121) — NVIDIA Developer Forums
  https://forums.developer.nvidia.com/t/cuda-13-2-dgx-spark-impact/363182
- LLMKube B200 validation matrix (GB10 is not a small B200; sm_100 rows
  cannot pass on sm_121) —
  https://github.com/defilantech/llmkube/blob/HEAD/docs/operations/b200-validation-matrix.md
