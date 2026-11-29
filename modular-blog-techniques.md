# Modular GPU Optimization Blog Posts — Technique Digest

Digest of Modular's GPU kernel blog posts, translated from Mojo into CUDA
equivalents for the LeetGPU solving session. Same pattern as
`cuda-for-llms-techniques.md`: every technique has a mechanism, its CUDA
translation, per-arch availability (sm_90 / sm_100 / sm_121), the LeetGPU
problem families it applies to, and the post it came from.

**"Sizzling" = swizzling.** There is no "sizzling" topic anywhere in Modular's
content. The user meant **swizzling** — shared-memory swizzle layouts for
bank-conflict avoidance. It is covered in depth in three of the posts below
(Blackwell Part 2 Kernel 3, TileTensor Part 1, Blackwell Part 4 Kernel 9,
plus a mention in Puzzle 33). See M10 and M11.

## Sources read in full

| # | Post | URL |
|---|------|-----|
| B1 | Matrix Multiplication on Blackwell, Part 1 — Introduction | https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-1-introduction |
| B2 | Matrix Multiplication on Blackwell, Part 2 — Using Hardware Features to Optimize Matmul | https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-2-using-hardware-features-to-optimize-matmul |
| B3 | Matrix Multiplication on Blackwell, Part 3 — The Optimizations Behind 85% of SOTA Performance | https://www.modular.com/blog/matrix-multiplication-on-nvidias-blackwell-part-3-the-optimizations-behind-85-of-sota-performance |
| B4 | Matrix Multiplication on Blackwell, Part 4 — Breaking SOTA | https://www.modular.com/blog/matrix-multiplication-on-blackwell-part-4---breaking-sota |
| S1 | Structured Mojo Kernels, Part 1 — Peak Performance, Half the Code | https://www.modular.com/blog/structured-mojo-kernels-part-1-peak-performance-half-the-code |
| S2 | Structured Mojo Kernels, Part 2 — The Three Pillars | https://www.modular.com/blog/structured-mojo-kernels-part-2-the-three-pillars |
| S3 | Structured Mojo Kernels, Part 3 — Composition in Practice | https://www.modular.com/blog/structured-mojo-kernels-part-3-composition-in-practice |
| S4 | Structured Mojo Kernels, Part 4 — Portability and the Road Ahead | https://www.modular.com/blog/structured-mojo-kernels-part-4-portability-and-the-road-ahead |
| P1 | Software Pipelining for GPU Kernels, Part 1 — The Pipeline Problem | https://www.modular.com/blog/software-pipelining-for-gpu-kernels-part-1-the-pipeline-problem |
| T1 | TileTensor, Part 1 — Safer, More Efficient GPU Kernels | https://www.modular.com/blog/tiletensor-part-1-safer-more-efficient-gpu-kernels |
| Z33 | Puzzle 33 — Tensor Core Operations | https://puzzles.modular.com/puzzle_33/puzzle_33.html |

Code for the Blackwell kernels is on GitHub (linked from B4); the posts are the
primary source here, not the code. All performance numbers below are Modular's
own measurements on a B200 (sm_100), BF16, 4096x4096x4096 unless stated.

## The headline: the full GEMM optimization ladder

This is the single most useful table in the whole series. It is Modular's
measured ladder from naive to beating cuBLAS (cuBLAS SOTA = 1763 TFLOPs,
B200 peak = 2250 TFLOPs, all 4096^3 BF16):

| Kernel | TFLOPs | % of cuBLAS | What changed |
|--------|--------|-------------|--------------|
| Ultra-naive (no tensor cores) | 5.6 | 0.3% | One thread per output element, FP32 accumulate |
| Tensor cores (TMA + tcgen05) | 155.0 | 8.8% | TMA loads, tcgen05 MMA into TMEM, TMEM→reg→GMEM |
| + Swizzling | 295.6 | 16.8% | 128B swizzle kills smem bank conflicts (B2 text reports 288.3; B4 table 295.6 — same kernel, different run) |
| + TMA store / stmatrix | 293.6 | 16.7% | Epilogue packs via stmatrix, stores via TMA (no speedup alone — sets up pipelining) |
| + 2SM MMA | 360.2 | 20.4% | Two SMs cooperate on one MMA |
| + Pipelining (warp specialization, 5–7 stages) | 1429.6 | 81.1% | Producer/consumer warps, multi-stage ring buffer |
| + Double-buffered output | 1493.0 | 84.7% | Overlap C write-out with next tile's MMA |
| + CLC persistent kernel | 1772.9 | 100.6% | Hardware work distribution, TMEM circular buffer, block swizzle |

**The lesson the ladder teaches:** tensor cores alone get you to ~9% of
cuBLAS. Swizzle doubles that. Everything up to kernel 5 is still only ~20%.
**Pipelining is the 4x jump** (360 → 1430 TFLOPs). If a LeetGPU solution has
tensor cores but no pipeline, it is leaving most of the performance on the
floor — exactly the gap the ladder quantifies.

## Arch legend (applies to every technique below)

- **sm_90 (H100/H200):** TMA yes, WGMMA yes (async, accumulators in
  registers), mbarrier yes, clusters yes, stmatrix yes. No TMEM, no tcgen05,
  no 2SM, no CLC.
- **sm_100 (B200):** everything — TMA, TMEM (256 KB/SM), tcgen05.mma,
  2SM MMA, CLC, stmatrix, clusters, 148 SMs, 228 KB smem+L1/SM.
- **sm_121 (GB10, our runtime verification box):** NO TMA, NO WGMMA/tcgen05,
  NO TMEM, NO clusters/DSMEM, NO TMA multicast. Tensor path is
  `mma.sync` (supermma). 128 KB smem, 4 tensor cores/SM, 24 MB L2 + 16 MB
  system-level cache. Warp specialization, pipelining, swizzling, block
  swizzling and persistent kernels still apply — built on `cp.async` /
  vectorized loads and `__syncthreads` / named barriers instead of
  mbarrier/TMA.
- **B200 L2 size discrepancy (unresolved):** B1 states 192 MB L2;
  `GPU_TECHNIQUES.md` lists 126 MB. Do not rely on either number until
  checked against NVIDIA's spec.

## Techniques

### A. Data movement

#### M01 — TMA bulk tensor loads (one thread issues a whole tile)
- **Mechanism:** The Tensor Memory Accelerator is a dedicated DMA engine.
  One leader thread issues a 2D tile copy GMEM→SMEM; the copy runs
  asynchronously and consumes no warp cycles. Completion is signaled
  through an mbarrier with an expected-bytes counter (`arrive.expect_tx`),
  and consumers wait on the matching phase (`mbarrier.try_wait.parity`).
  A K-major tile of BM×BK is loaded per TMA call; BK is limited by the
  MMA core-matrix width (16B of K per copy in the canonical layout), so
  multiple TMA calls per tile are needed without swizzle (see M10).
- **CUDA translation:** `cuTensorMap` + `cp.async.bulk.tensor.2d.shared::cta.
  global.mbarrier::complete_tx::bytes` (PTX inline asm, or CUTLASS/CuTe
  `cute::TMA`). mbarrier via `<cuda/barrier>` (`cuda::barrier`) or PTX
  `mbarrier.init` / `mbarrier.arrive.expect_tx` / `mbarrier.try_wait`.
  One elect-one warp/thread issues; all other warps do not touch addresses.
- **Arch:** sm_90 yes, sm_100 yes, sm_121 **no** — fall back to M02.
- **Applies to:** every tiled GEMM, attention (K/V streaming), conv2d,
  grouped GEMM. This is the single highest-value sm_90/sm_100 technique
  after tensor cores themselves.
- **Source:** B2 (Kernel 2), B1 (Hopper/Blackwell overview).

#### M02 — cp.async / vectorized-load fallback for sm_121 (and the pre-TMA path)
- **Mechanism:** Where TMA does not exist, the same tile-load job is done
  by all threads cooperatively: `cp.async.cg` (16B per thread) or plain
  vectorized `float4` loads GMEM→SMEM, followed by `cp.async.commit_group`
  / `cp.async.wait_group` or `__syncthreads`. B1's history section is
  explicit: pre-Ampere this was double buffering with multiple CTAs per
  SM; Ampere's `cp.async` lets one CTA overlap loads with MMA.
- **CUDA translation:** `cp.async.cg.shared.global` (sm_80+), or
  `float4`/`float2` loads + `__syncthreads`. Keep the same ring-buffer
  pipeline shape as M13 — only the load primitive changes, so the
  sm_121 variant shares structure with the sm_90/sm_100 TMA variant.
- **Arch:** all (this IS the sm_121 load path; also the sm_90 fallback).
- **Applies to:** every tiled kernel on sm_121; every kernel where TMA
  descriptors are awkward (irregular shapes, gathered loads).
- **Source:** B1 (pre-Ampere/Ampere sections), B2 (by contrast with TMA).

#### M03 — TMA store + stmatrix epilogue (pack registers → smem → GMEM in one shot)
- **Mechanism:** Writing 2 BF16 values (4B) per store wastes the store
  path (Blackwell supports up to 32B per `st.global`). Instead: cast the
  FP32 accumulator fragments to BF16 and pack them into smem with
  `stmatrix`, which stores 8×16B core matrices in exactly the
  `tcgen05.ld 16x256b` fragment layout (up to four 2×2 core matrices per
  instruction; a 16×64 warp tile takes 4 iterations). The smem tile is
  128B-swizzled (BN×2B = 128B) to avoid bank conflicts on the pack. Then
  one TMA store per 64-column slice moves the whole tile to GMEM
  asynchronously. Before the store, `fence.proxy.async` (M04) makes the
  smem writes visible to TMA. Multiple threads can issue TMA stores in
  parallel (TMA_BN = 64 for 128B swizzle + BF16; BN=128 → two stores by
  two threads). Alone this kernel was 0.7% *slower* (293.6 TFLOPs) —
  its value is that it makes the epilogue asynchronous, which pipelining
  (M13/M14) then exploits.
- **CUDA translation:** `stmatrix.sync.aligned.m8n8.x4.shared.b16` (PTX)
  for the pack; `cp.async.bulk.tensor.2d.global.shared::cta.bulk_group`
  for the store; `fence.proxy.async.shared::cta` before it; commit/wait
  groups (`cp.async.bulk.commit_group` / `cp.async.bulk.wait_group.read`)
  to overlap stores with the next tile. sm_121: no TMA store — pack with
  stmatrix (verify availability with a compile check; stmatrix is sm_90+
  ISA) and store with vectorized `float4` `st.global`.
- **Arch:** sm_90 yes, sm_100 yes, sm_121 partial (stmatrix yes*,
  TMA store no).
- **Applies to:** GEMM epilogues, attention output write-out, any kernel
  whose output is a tile (conv2d, grouped GEMM).
- **Source:** B2 (Kernel 4).

#### M04 — fence.proxy.async: ordering generic-proxy writes before async-proxy reads
- **Mechanism:** TMA (async proxy) cannot see smem writes made by normal
  stores (generic proxy) until a `fence_async_view_proxy` is issued.
  Missing it is a silent race: the store lands but TMA reads stale smem.
- **CUDA translation:** PTX `fence.proxy.async.shared::cta;` (or
  `fence.proxy.async::generic` for GMEM) between the smem pack and the
  TMA store issue. CUTLASS wraps it as `cutlass::arch::fence_view_async_
  shared()`. Same fence is required before any TMA load reads smem that
  generic-proxy code wrote (e.g. scale-factor staging, M25).
- **Arch:** sm_90/sm_100 (with TMA); sm_121 N/A (no async proxy).
- **Applies to:** any TMA-store kernel; also TMA-load of smem-produced
  data (e.g. transposed tiles staged in smem).
- **Source:** B2 (Kernel 4, TMA store section).

### B. Tensor-core compute

#### M05 — tcgen05 MMA with TMEM accumulator (sm_100)
- **Mechanism:** `tcgen05.mma` reads A/B operands directly from smem
  (via smem descriptors encoding layout, LBO/SBO strides and swizzle
  mode) and accumulates into **tensor memory (TMEM)** — a 256 KB/SM
  register-like space private to the tensor cores — instead of registers.
  This breaks Hopper's WGMMA dependency on registers: the consumer warp
  no longer holds the accumulator in registers, so more registers are
  free for pipelining. The instruction is async: one thread issues it,
  `tcgen05.commit` (`mma_arrive`) links it to an mbarrier, and consumers
  wait on the barrier phase. K-dimension per instruction is 32B
  (16 BF16/FP16 elements), so BK=64 needs 4 MMA iterations per K-tile
  (nested tiling: BM×BN×BK block tile → 16-element K-slices). The
  instruction descriptor (`idesc`, 32-bit) encodes shape, dtype, transpose
  and sparsity and is constant across iterations; the smem descriptors
  (`adesc`/`bdesc`) advance across K-slices. Allocation is non-trivial:
  issued by a single warp (not a single thread), the TMEM address comes
  back via smem, and a `barrier()` makes the allocation visible to all
  threads. First MMA uses `c_scale=0` (initialize), later ones `c_scale=1`
  (accumulate).
- **CUDA translation:** PTX `tcgen05.mma.cta_group::1.sync.aligned.m64n64k16.
  f32.bf16.bf16` (shape/dtype suffixes vary) via inline asm; allocation
  via `tcgen05.alloc` / `tcgen05.dealloc` / `tcgen05.release_allocation_
  lock`; or CUTLASS SM100 GMMA (`cute::SM100_MMA_Traits`, `cute::GMMA::
  ss_op`). In raw CUDA this is PTX-only — there is no CUDA C++ intrinsic.
- **Arch:** sm_100 only. sm_90 → M07 (WGMMA, registers). sm_121 → M07
  (mma.sync).
- **Applies to:** GEMM, grouped GEMM, attention QK/PV matmuls, any
  matmul-shaped inner loop on B200.
- **Source:** B2 (Kernel 2, MMA + TMEM sections and Appendix on
  descriptors), B1 (Blackwell 3-stage pipeline).

#### M06 — TMEM → registers via tcgen05.ld (16×256b fragment load)
- **Mechanism:** TMEM is private to the tensor cores; the only way out is
  `tcgen05.ld` into registers. Each warp reads 16 lanes and the warpgroup
  reads 64 lanes per load; each load moves 256 bits (8 FP32 elements)
  per thread across TMEM columns, repeated BN/8 times (BN=64 → 8 repeats,
  32 FP32 elements per thread). The per-thread fragment layout is fixed
  by hardware (PTX ISA Figure 185/215): each thread ends with a known set
  of (row, col) elements. The matching GMEM store is then expressed as a
  `vectorize[1,2]` + `distribute[row_major(8,4)]` view — i.e. treat each
  thread's fragment as 2-element vectors distributed 8×4 over the warp —
  which reproduces NVIDIA's layout exactly and makes the register→GMEM
  store a simple loop over sub-tiles. After the load, deallocate TMEM
  (`tcgen05_release_allocation_lock`, `tcgen05_dealloc`).
- **CUDA translation:** PTX `tcgen05.ld.sync.aligned.16x256b` (+
  `tcgen05.load_wait`); in CUTLASS, the SM100 epilogue (`cute::SM100_
  TmemLoad`). On sm_90/sm_121 there is no TMEM step — the accumulator is
  already in registers in WGMMA/mma.sync fragment layout, so the same
  `vectorize`+`distribute` reasoning applies directly to the fragment
  registers (this is the standard CUTLASS epilogue fragment→GMEM mapping).
- **Arch:** sm_100 only for the load itself; the fragment-mapping idea
  applies on all archs.
- **Applies to:** every GEMM/attention epilogue.
- **Source:** B2 (sections 3–4, TMEM→registers and registers→GMEM).

#### M07 — WGMMA (sm_90) and mma.sync (sm_121): the non-TMEM tensor-core paths
- **Mechanism:** Hopper's `wgmma` is async like tcgen05 but accumulates
  into **registers**, so consumer warps hold the accumulator and register
  pressure limits pipelining depth — the exact problem TMEM solves on
  Blackwell (B1: "Hopper's problem: WGMMA consumers use lots of registers
  and contention between the tensor core and the ALUs"). Completion is
  tracked with `wgmma.commit_group` / `wgmma.wait_group N`. On GB10 there
  is no WGMMA at all: the tensor path is warp-synchronous `mma.sync`
  (supermma), fragments loaded from smem/registers with `ldmatrix` or
  manual fragment loads.
- **CUDA translation:** sm_90: PTX `wgmma.mma_async.sync.aligned.m64n64k16.
  f32.bf16.bf16` (+ `wgmma.fence`, `wgmma.commit_group`,
  `wgmma.wait_group`), or CUTLASS SM90 GMMA. sm_121: `mma.sync.aligned.
  m16n8k16.row.col.f32.bf16.bf16.f32` (+ `ldmatrix.sync.aligned.m8n8.x4.
  shared.b16` for fragment loads), or the `nvcuda::wmma` API for the
  simplest cases. Keep the same tile/pipeline skeleton as M05/M13 and
  swap only the MMA primitive — this is exactly the per-arch lowering
  M26 prescribes.
- **Arch:** WGMMA sm_90 only; mma.sync sm_90/sm_100/sm_121 (slowest on
  sm_100, fastest-available on sm_121).
- **Applies to:** every tensor-core LeetGPU problem, per arch.
- **Source:** B1 (Ampere/Hopper/Blackwell comparison), B2 (by contrast),
  P1 (WGMMA vs UMMA scheduling note).

#### M08 — 2-SM cooperative MMA (two SMs, one MMA)
- **Mechanism:** A cluster of 2 CTAs cooperates on a single MMA: both
  SMs' tensor cores work on the same output tile, synchronized through
  cluster mbarriers. This roughly doubles the tensor throughput available
  per output tile and is what lets a 128-wide tile use 2 SMs instead of
  leaving one idle. Cost: cluster launch + cross-CTA synchronization
  overhead, so it only wins on tiles large enough to amortize it.
  Measured: 293.6 → 360.2 TFLOPs (+23%).
- **CUDA translation:** launch with `cudaLaunchKernelEx` cluster dims
  (2,1,1) / `__cluster_dims__`; PTX `tcgen05.mma.cta_group::2` (the
  `cta_group::2` qualifier is the 2SM form); cluster mbarrier sync via
  `mbarrier.arrive` with `.shared::cluster` scope / `barrier.cluster.
  arrive` + `barrier.cluster.wait`. In CUTLASS: SM100 GMMA with
  `ClusterShape<2,1,1>`.
- **Arch:** sm_100 only. sm_90: no 2SM form of WGMMA. sm_121: no clusters.
- **Applies to:** large-tile GEMM / grouped GEMM on B200 where a single
  SM's tensor cores are the bottleneck and the tile is big enough.
- **Source:** B3 (Kernel 5).

#### M09 — Warp-level fragment model (Puzzle 33: load_a / load_b / load_c / mma / store_d)
- **Mechanism:** The tensor-core programming model at its smallest: a
  warp owns a WM×WN output tile; the K-loop is split into MMA fragments
  (16×8×8 in the puzzle: A 16×8, B 8×8, C 16×8); per fragment, load A/B/C
  fragments from smem/registers, issue one MMA (`D = A×B + C`), store
  back to the accumulator. Warps are mapped to output tiles by
  `warp_id`, `warps_in_n = BN//WN`, `warps_in_m = BM//WM`, with a
  `warp_is_active` guard for warps whose row falls outside the block
  tile. Tiling parameters are multiples of the warp size (32 threads on
  NVIDIA). The puzzle's own profiling is a warning (see M27): its naive
  tensor-core version was 8.6× *slower* than the plain tiled version.
- **CUDA translation:** `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`
  (or k16 for bf16) + `ldmatrix` fragment loads; or `nvcuda::wmma`
  fragments (`load_matrix_sync` / `mma_sync` / `store_matrix_sync`).
  This is the correct *first* tensor-core implementation for any new
  GEMM-family problem — then apply M10/M13/M14 on top.
- **Arch:** all (mma.sync everywhere; wgmma/tcgen05 are the faster
  per-arch upgrades).
- **Applies to:** first tensor-core version of any GEMM/attention problem;
  the fragment-indexing pattern (mma_m / mma_k / mma_n triple loop) is
  directly reusable.
- **Source:** Z33 (skeleton, solution walkthrough, "key insight" section).

### C. Swizzling ("sizzling")

#### M10 — Shared-memory swizzle: XOR the address, kill the bank conflict
- **Mechanism:** Shared memory has 32 banks × 4B; a bank serves one
  request per cycle, so a warp can move at most 128B/cycle. If two threads
  hit the same bank with different addresses, the accesses serialize —
  a bank conflict. A row-major BM×BK tile with BK=64 (128B rows) maps
  each 8-row core matrix onto the same banks 0–3: an **8-way conflict**
  per core matrix, i.e. every row written sequentially. Swizzling XORs
  row bits into the column offset so the same logical column lands in
  different banks on different rows. The canonical 128B pattern is
  `Swizzle<3,4,3>`: 3 = 2^3 = 8 rows per core matrix; 4 = 2^4 = 16B core
  width (8 BF16 elements); 3 = 2^3 = 8 chunks of 16B spanning all 32
  banks (128B). In general `Swizzle(bits, base, shift)` XORs bits
  `[base+shift, base+shift+bits)` of the offset into bits
  `[base, base+bits)`: `swizzled = offset ^ ((offset & yyy_mask) >> shift)`.
  A swizzle cannot be expressed as an affine (shape, stride) transform —
  it is a non-linear bit permutation, which is why it needs its own
  layout component (see M24). The payoff is large: bank conflicts were
  cutting performance roughly in half (155 → 288.3 TFLOPs, +87%, from
  swizzle alone). With the swizzle, a single row-major BM×BK tile with
  BK=64 can be loaded by **one** TMA call instead of many 16B-K slices.
  The only code change is telling TMA and the MMA descriptor which
  swizzle mode to use (`TensorMapSwizzle.SWIZZLE_128B`, encoded in the
  smem descriptor via `MMASmemDescriptor.create[SBO, LBO, swizzle]`).
- **CUDA translation:** CuTe `cute::Swizzle<3,4,3>` composed with the smem
  layout (`composition(Swizzle<3,4,3>{}, make_layout(...))`), or
  `CU_TENSOR_MAP_SWIZZLE_128B` in the `cuTensorMap` descriptor for TMA,
  or the manual XOR in a hand-rolled smem index function:
  `col_swizzled = col ^ ((row >> 3) & 0x7)`-style, recomputed per tile
  shape and dtype. Rule of thumb: the swizzle atom width in bytes should
  equal the TMA/MMA core-matrix width (16B for BF16 K-slices; 128B total
  span for the full pattern). Always verify with `ncu` shared-memory
  bank-conflict counters (see M27) — a wrong swizzle is silent.
- **Arch:** all — swizzle is a layout property, not an instruction. It is
  the highest-value technique on sm_121, where there is no TMA/TMEM to
  hide behind.
- **Applies to:** **every** smem-tiled kernel in the repo. Any solution
  staging tiles in smem without a swizzle is paying up to 2× for it.
  First check in any backfill audit.
- **Source:** B2 (Kernel 3 — banks, conflicts, worked XOR example,
  128B pattern, appendix math), T1 (swizzle as a layout component,
  `Swizzle(3,0,3)` on a 32×8 tile), Z33 (swizzle patterns in the
  TensorCore API), S2 (swizzle carried in TileTensor).

#### M11 — Block swizzle / rasterization: reorder CTA→tile mapping for L2 reuse
- **Mechanism:** With a naive row-major CTA schedule, the tiles running
  concurrently in one wave share few A/B tiles: in Modular's 6×5-cluster
  example, wave 0 needed 6 distinct A tiles and 2 distinct B tiles from
  GMEM, and most could not be reused before L2 eviction. Block swizzling
  walks `block_swizzle_size` tiles across N (zig-zag) before stepping
  down M, so each wave's tiles share the same A/B strips and L2 hit rate
  jumps. The optimal `block_swizzle_size` depends on problem shape and
  cluster size — it is an autotuning parameter (M19), not a constant.
- **CUDA translation:** remap `blockIdx` → (tile_m, tile_n) through a
  grouped ordering instead of row-major: e.g. group tiles into panels of
  `SWIZ × num_tiles_m`, walk N within a panel, then step M. CUTLASS
  provides this as rasterization (`cute::Rasterization` /
  `cutlass::gemm::collective` tile schedulers, `SwizzleAtom`); in raw
  CUDA it is ~10 lines of index math at kernel start. Cost: zero — it
  is pure scheduling.
- **Arch:** all (pure index math; no hardware feature).
- **Applies to:** GEMM, grouped GEMM, conv2d — any kernel where many
  CTAs read overlapping A/B strips. Especially valuable on sm_121, where
  the 24 MB L2 + 16 MB SLC is the main reuse buffer.
- **Source:** B4 (Kernel 9, wave diagrams, worked wave-0 load count).

### D. Pipelining and warp specialization

#### M12 — Warp specialization: one role per warp, mbarrier as the only interface
- **Mechanism:** Split the CTA's warps into roles that each do exactly
  one job and never touch the others' state: **producer/load warp**
  (issues TMA loads, nothing else), **MMA/consumer warp(s)** (issue MMA,
  nothing else), **epilogue warp(s)** (TMEM→smem→GMEM write-out),
  **scheduler warp** (CLC work distribution, M18). Roles communicate only
  through mbarrier full/empty pairs on a ring buffer. The load warp
  acquires a producer stage, issues TMA, signals completion; the MMA warp
  waits on the consumer side, computes, signals the output pipeline. No
  warp ever waits on a `__syncthreads` — that would serialize the roles
  and destroy the overlap. The structured-kernel version (S2) makes this
  explicit in code: `if WarpRole.is_main_load()`, `is_mma()`,
  `is_epilogue()`, `is_scheduler()`, each with its own pipeline object.
  Warp specialization is what turns the three hardware units (TMA,
  tensor cores, CUDA cores) from sequential into concurrent — it is the
  precondition for M13.
- **CUDA translation:** `warp_id = threadIdx.x / 32` branches; producer
  warps issue `cp.async.bulk` (or `cp.async` on sm_121); consumer
  warpgroups issue `wgmma`/`tcgen05.mma`/`mma.sync`; epilogue warps run
  M03/M06. Synchronization is `mbarrier` arrive/wait on sm_90/sm_100
  (or `cuda::barrier` / `__syncthreads` + named barriers on sm_121).
  One subtlety from B2: TMA issue and MMA issue are both single-thread
  operations — use `elect_one_sync()` / `elect_one_warp` so exactly one
  thread per role issues.
- **Arch:** pattern applies on all; mbarrier/TMA form sm_90/sm_100,
  barrier/`cp.async` form sm_121.
- **Applies to:** every GEMM/attention/fused kernel that is currently a
  single-role `__syncthreads` loop. This is the highest-leverage
  structural change in the whole digest after M13.
- **Source:** B3 (Kernel 6, warp roles), S1/S2 (roles + TilePipeline),
  P1 (producer/consumer warp groups, Level 1 pipelining).

#### M13 — Multi-stage ring-buffer pipeline (5–7 stages, smem-budgeted)
- **Mechanism:** A/B tiles live in a ring buffer of N smem stages
  (Modular uses 5–7 in the 7-warp matmul; FA3 uses 2, FA4 uses 4 —
  quad-buffered). The producer fills stage `i mod N` while the consumer
  reads stage `(i-1) mod N`; full/empty mbarriers per stage enforce the
  ordering, and a write-after-read edge of distance N in the dependency
  graph (P1) is exactly the statement "slot `i` is not overwritten until
  iteration `i+N`". Stage count is set by the smem budget: each stage
  costs (BM×BK + BK×BN) × 2B; with 228 KB smem the trade is stages vs
  tile size (bigger tiles = fewer stages). Prologue fills the pipeline,
  steady state runs all units concurrently, epilogue drains it — the
  prologue/epilogue are hand-written special cases, not the loop body.
  Measured effect, kernel 6: 360.2 → 1429.6 TFLOPs (4×, 81.1% of cuBLAS).
  The pipeline is the whole game; kernels 1–5 without it peak at 20%.
- **CUDA translation:** `extern __shared__` ring buffer + one
  `mbarrier` pair (full/empty) per stage, or `cuda::pipeline` /
  CUTLASS `PipelineTmaAsync` / `PipelineAsync`. Stage count is a
  `constexpr` template parameter; sweep it (2,3,4,5,6,7) per problem and
  record the winner in the transcript. On sm_121 the same ring buffer
  works with `cp.async` + `__syncthreads`-free stage barriers (use
  `barrier` arrive/wait via `cuda::barrier` or inline PTX `barrier.
  arrive`/`barrier.try_wait`).
- **Arch:** all (the mechanism is arch-independent; only the load/MMA
  primitives differ).
- **Applies to:** GEMM, attention (K/V streaming), conv2d, grouped GEMM,
  SSM/selective-scan (state streaming), any loop that streams tiles.
- **Source:** B3 (Kernel 6), S3 (5–7 stage pipeline), P1 (ring buffer,
  WAR distance = buffer depth, prologue/epilogue).

#### M14 — Double-buffered output / TMEM as a circular buffer
- **Mechanism:** With a single TMEM accumulator address, the epilogue
  warps block the MMA warps: while TMEM→SMEM→GMEM write-out runs, the
  producer/consumer warps sit idle, because computing the next tile
  would overwrite the TMEM the epilogue is reading. Fix: treat TMEM as
  a circular buffer — split it into halves (e.g. MMA_N=256 → epilogue
  writes columns 0–255 while MMA accumulates into columns 256–511),
  guarded by `accum_full` / `accum_empty` mbarriers. The same idea at
  the kernel-7 level (before TMEM buffering): double-buffer the smem
  output staging so the C write-out of tile `i` overlaps the MMA of tile
  `i+1`. Measured: 1429.6 → 1493.0 TFLOPs (kernel 7, double-buffered
  output).
- **CUDA translation:** sm_100: two TMEM accumulator allocations (or one
  allocation with a column offset per stage) + two mbarrier pairs; the
  MMA warp waits on `accum_empty`, writes `tmem_addr | tmem_offset`,
  signals `accum_full`; the epilogue warp waits on `accum_full`, reads
  `tmem_addr | (warp_id*32<<16) + tmem_offset + stage*stageN`, signals
  `accum_empty`. sm_90/sm_121: two smem output staging buffers (or two
  register accumulator sets) ping-ponged the same way — the pattern is
  identical, only the buffer lives in smem/registers instead of TMEM.
- **Arch:** TMEM form sm_100 only; double-buffered smem/register form all.
- **Applies to:** GEMM, attention (O write-out), any kernel where the
  epilogue is on the critical path.
- **Source:** B3 (Kernel 7, double-buffered output), B4 (TMEM circular
  buffer section).

#### M15 — Ping-pong scheduling (two consumers alternate on one resource)
- **Mechanism:** Instead of one consumer warpgroup doing all MMA work
  cooperatively, split the consumers into two groups that alternate:
  while group A issues MMA on the current tile, group B waits for (or
  loads) the next tile, then they swap. This is the "ping-pong" half of
  the cooperative-vs-ping-pong scheduling choice in S4: cooperative
  scheduling shares the MMA work across all consumer warps at once;
  ping-pong serializes the two groups in time so each group gets the
  full tensor-core pipe without interleaving stalls. On AMD (S4) the same
  idea is implemented as double buffering with the MFMA unit; the
  structured-kernel point is that the *schedule* is a parameter of the
  pipeline, not a rewrite of the kernel — the same TileOp/TilePipeline
  components run under either schedule.
- **CUDA translation:** two consumer warpgroups (e.g. warps 4–7 and 8–11)
  with a shared stage index and a ping-pong mbarrier; group A consumes
  even stages, group B odd stages. Benchmark both schedules per problem
  — Modular's data shows the winner depends on tile size and stage
  count, so this is a sweep parameter, not a fixed choice.
- **Arch:** all (it is a scheduling pattern; on sm_100 it composes with
  TMEM double buffering, M14).
- **Applies to:** GEMM, attention (dual-Q in FA4 is a form of this, M22),
  any warp-specialized kernel with ≥2 consumer warpgroups.
- **Source:** S4 (ping-pong double buffering, cooperative vs ping-pong),
  B3 (consumer warpgroup structure).

#### M16 — Two-level pipelining (inter-warp-group + intra-warp-group)
- **Mechanism:** FA3/FA4 overlap at two levels at once. **Level 1
  (inter-warp-group):** a producer warp group runs TMA loads while a
  consumer warp group runs everything else, communicating through the
  smem ring buffer (M13). **Level 2 (intra-warp-group):** inside the
  consumer group, tensor-core ops and CUDA-core ops overlap — `wgmma_qk`
  fires asynchronously and while it runs the CUDA cores do
  rowmax/softmax/rescale from the *previous* iteration, tracked by
  `commit_group` / `wait_group(N)`. The `wait_group(N)` argument is
  determined by the schedule, not by the algorithm: stage assignments
  from the dependency graph say exactly where each commit/wait goes.
  Getting Level 2 right is what separates a correct-but-slow attention
  kernel from a fast one — the sequential FA3 loop leaves two of three
  units idle at every step.
- **CUDA translation:** producer warpgroup = TMA + mbarrier; consumer
  warpgroup = `wgmma`/`tcgen05.mma` issued async + CUDA-core math
  (softmax, rescale, casts) on the previous tile's S/P fragments while
  the MMA is in flight; `wgmma.commit_group` after each MMA issue,
  `wgmma.wait_group<N>` before touching the fragment it produced.
  On sm_121: `mma.sync` is synchronous, so Level 2 becomes
  software-interleaved instead — issue MMA for tile `i+1`'s QK while
  CUDA cores finish tile `i`'s softmax, using separate warps for the
  two jobs.
- **Arch:** Level 1 all; Level 2 in async form sm_90/sm_100, emulated
  form sm_121.
- **Applies to:** attention problems (varlen-causal-attention,
  attention-with-sinks, softmax-attention-backward,
  fused-qkv-rope-kv-cache-update), fused QKV + attention kernels.
- **Source:** P1 (two levels, FA3 8-op loop, commit/wait placement).

### E. Scheduling and tuning

#### M17 — Persistent kernels + software tile scheduler
- **Mechanism:** A kernel launch is a wave of CTAs; between waves the
  hardware re-initializes smem and barriers and pays CTA launch overhead.
  A persistent kernel launches exactly as many CTAs as there are SMs and
  keeps them resident: each CTA finishes a tile, asks a scheduler for the
  next tile coordinates, and keeps going for `Num_Tiles / Num_SMs`
  iterations. This eliminates per-wave re-initialization and lets one
  tile's write-out overlap the next tile's load. The scheduler is a tiny
  object: `fetch_next_work()` returns the next (tile_m, tile_n) or
  invalid; the static version (`idx += num_idle_ctas`) assumes all SMs
  are always available to this kernel — false under concurrent kernels,
  which is why Blackwell adds hardware CLC (M18). The persistent form
  is what makes the pipeline's prologue/epilogue cost amortize to zero
  over many tiles.
- **CUDA translation:** `gridDim = numSMs` (query via
  `cudaDeviceGetAttribute(multiProcessorCount)` or `occupancy` API);
  `__device__` work counter via `atomicAdd` on a global counter, or a
  precomputed tile list indexed by `atomicAdd`; loop `while ((tile =
  next_work()) >= 0)`. Cooperative-groups grid sync is NOT needed — the
  scheduler is just an atomic counter. Add M11 block swizzle to the tile
  order the scheduler hands out.
- **Arch:** all — this is pure software and works on sm_121 too. It is
  the single most portable big win in the series.
- **Applies to:** GEMM, grouped GEMM (variable tile counts per group are
  a natural fit for a work queue), batched problems, conv2d.
- **Source:** B4 (Kernel 8, waves, static scheduler), B1 (Hopper
  persistent kernels).

#### M18 — Cluster Launch Control (CLC): hardware work distribution
- **Mechanism:** Blackwell's on-silicon scheduler replaces the software
  tile distributor. Launch as many CTAs as the problem needs; a
  **scheduler warp** (warp 4 of the 1st CTA in a cluster) "cancels" work
  tiles by assigning them to idle SMs (`clusterlaunchcontrol_try_cancel`
  with multicast), writes the 16-byte tile coordinates into a dedicated
  smem location in every CTA of the cluster, and signals arrival of the
  16 bytes. CTAs wait on the full mbarrier, read the coordinate, and
  signal the empty mbarrier back (`arrive_cluster`). The CLC fetches
  themselves are pipelined (2-stage: the scheduler warp races ahead
  writing the next coordinate while the load warp still works on the
  current one; it only stalls when the pipeline wraps and the coordinate
  has not been fetched). Effect: the scheduling overhead overlaps the
  next wave's TMA load, and idle/busy SMs are handled by hardware
  instead of the static scheduler's blind assumption. Kernel 8 with CLC:
  1493.0 → 1772.9 TFLOPs (100.6% of cuBLAS).
- **CUDA translation:** sm_100 only: PTX
  `clusterlaunchcontrol.try_cancel` (+ `mapa` for the multicast smem
  address) via inline asm; or CUTLASS SM100 tile scheduler
  (`cutlass::gemm::collective::TileScheduler` with CLC). **There is no
  equivalent on sm_90 or sm_121** — there, use the M17 software
  scheduler (atomic work queue), which gets most of the benefit without
  the hardware.
- **Arch:** sm_100 only.
- **Applies to:** large GEMM / grouped GEMM on B200 where wave
  quantization and launch overhead matter.
- **Source:** B4 (Kernel 8, CLC scheduler deep dive, pipelined fetches).

#### M19 — Shape-aware tile selection + autotuning
- **Mechanism:** Production shapes are not square 4096^3. M depends on
  batch/prompt length (O(10^2)–O(10^3)); N and K come from the model.
  The kernel parameters — MMA shape, pipeline stages, block swizzle
  size — must be chosen per shape to minimize work per SM, i.e. to make
  the CTA count land on a multiple of the SM count. Modular's example
  (Gemma 3 27B, 512×8192×5376): a 256×256 MMA shape creates 128 CTAs on
  a 148-SM B200 (20 SMs idle); shrinking to 256×224 creates exactly 148
  CTAs. Some shapes need a subtle trade between pipeline stages and
  output tiles that is hard to compute by hand — Modular uses its
  `kbench` autotuner to pick parameters per shape. With autotuning, MAX
  matches or exceeds SOTA by up to 6% on real Gemma 3 27B shapes.
- **CUDA translation:** a small autotune harness over the existing
  bench: sweep (BM, BN, BK, stages, swizzle size, schedule) per problem
  shape and record the winner in the problem's transcript and README.
  This is already the repo's PERFORMANCE.md discipline — extend the sweep
  grid with tile-shape variants that target CTA-count ≈ SM-count
  multiples (148 on B200, 132 on H100/H200, 192 on GB10 — verify SM
  counts per device at runtime, do not hardcode).
- **Arch:** all (parameter choice is arch-independent; the SM count
  differs per arch).
- **Applies to:** every GEMM-family problem; grouped GEMM (per-group
  shapes); attention with variable sequence lengths.
- **Source:** B4 ("Applying to Shapes in Production").

### F. Attention-specific

#### M20 — Online softmax (single-pass, running max/sum + rescale)
- **Mechanism:** Softmax needs the full row's max and sum, but tiling
  only shows one B_N-wide slice at a time. Online softmax (Milakov &
  Gimelshein 2018) keeps a running max `m`, running sum `l`, and output
  accumulator `O`, correcting all prior terms when the max moves:
  `alpha = exp(m_old - m_new)`; `l = alpha*l + rowsum(exp(S - m_new))`;
  `O = alpha*O + exp(S - m_new)*V`. After the last tile, `O/l` is the
  exact result. FA4's optimization: skip the rescale when the max barely
  moves — `m = new_max if new_max > m + 8 else m` — which bounds the
  post-softmax max by 2^8 and keeps later ops overflow-free. When
  `m_new == m_old` (the common case after the first few tiles),
  `alpha = 1` and the rescale is a no-op.
- **CUDA translation:** per-row `m`/`l` in registers; `rowmax` via warp
  shuffle reduction (`__shfl_xor_sync`) or `__reduce_max_sync`;
  `exp` via `__expf` (fast-math) or `expf` (accurate) — benchmark both;
  rescale is a per-element FMA on the O accumulator. The FA4 skip rule
  is a one-line branch. Keep `m`/`l` in registers (P1: they are the only
  attention state that must live in registers; S/P/O live in TMEM on
  sm_100).
- **Arch:** all.
- **Applies to:** every attention problem (varlen-causal-attention,
  attention-with-sinks, softmax-attention-backward,
  fused-qkv-rope-kv-cache-update, decaying-causal-attention), and any
  row-wise softmax.
- **Source:** P1 (online softmax section, FA4 skip rule), B3 by
  implication (attention is the motivating fused kernel).

#### M21 — FA3/FA4 pipeline schedules: think in dependency graphs
- **Mechanism:** The FA3 inner loop is 8 operations on 3 units (TMA,
  tensor cores, CUDA cores) with 13 dependency edges: 9 same-iteration
  read-after-write, 2 loop-carried recurrences (d=1, the m/l/O
  correction), 2 write-after-read anti-dependencies (d=2, double-buffered
  smem). FA4 (Blackwell) is 14 operations on 5 units with initiation
  interval T=4 and 2 pipeline stages, 28 edges: 18 same-iteration, 6
  loop-carried (d=1), 4 WAR (d=4, quad-buffered smem). The schedule —
  which op runs on which unit in which cycle — is a solution to that
  graph, found by a constraint solver in milliseconds; the solver's FA3
  schedule matches the hand-written production kernel exactly. The
  practical takeaway for hand-written CUDA: draw the graph before writing
  the loop. Every edge is a synchronization primitive you must place
  (mbarrier wait/arrive, commit/wait group, or a plain register
  dependency); every missing edge is a silent race; every extra
  synchronization is lost overlap. `compute-sanitizer --tool racecheck`
  does **not** catch TMA or async WGMMA/UMMA races, and `printf` debugging
  changes timing enough to mask them — so the graph is the verification
  tool, plus `compute-sanitizer --tool synccheck` where applicable and
  determinism runs (same input → bit-identical output across runs).
- **CUDA translation:** for each attention kernel, write the 8-op (FA3)
  or 14-op (FA4) op list with unit annotations in the transcript, then
  implement: TMA loads (M01), async MMA (M05/M07), CUDA-core
  rowmax/softmax/rescale (M20), `wgmma.commit_group` /
  `wgmma.wait_group(N)` placed per the stage assignment. On sm_121 the
  same graph applies with `mma.sync` + `cp.async` primitives.
- **Arch:** FA3 schedule sm_90; FA4 schedule sm_100; graph thinking all.
- **Applies to:** all attention problems; any fused multi-stage kernel
  (fused QKV + RoPE + KV-cache update is the same shape: load → MMA →
  elementwise → MMA → store).
- **Source:** P1 (FA3/FA4 loops, dependency graphs, solver, debugging
  section).

#### M22 — Dual-Q-tile KV sharing / GQA-aware loading
- **Mechanism:** FA4 processes **two Q tiles simultaneously against the
  same KV stream**: Q0 and Q1 share each K/V load but keep independent
  statistics (m0/l0/O0, m1/l1/O1) and independent accumulators (S0/P0/O0,
  S1/P1/O1 in TMEM). The inner loop becomes 14 ops across 5 roles
  (512 threads, 16 warps: @load warp 13, @mma warp 12, @s0 warps 0–3,
  @s1 warps 4–7, @corr warps 8–11). Rowmax→softmax→rowsum runs as an
  indivisible fused sequence per tile within each statistics warp group.
  The same sharing idea applies one level up: GQA shares one KV head
  across 4 Q heads (Qwen3-8B example: d=128, 32 Q heads, 8 KV heads,
  N up to 32768), cutting KV-cache reads 4× for the same Q compute.
  A 128×128 Q block is 32 KB — it fits in smem once and is reused every
  inner iteration while K/V tiles stream through.
- **CUDA translation:** load Q once into smem (or registers for decode,
  M=1); stream K/V tiles; run two QK→softmax→PV chains per KV tile with
  separate accumulators; for GQA problems, assign 4 Q heads per KV head
  to one CTA and load the KV tile once. This is a 2× arithmetic-intensity
  win on the KV loads for free.
- **Arch:** FA4 dual-Q form sm_100 (needs TMEM for two accumulator
  sets); GQA sharing all archs.
- **Applies to:** attention-with-sinks, varlen-causal-attention,
  fused-qkv-rope-kv-cache-update, any GQA attention problem.
- **Source:** P1 (FA4 loop, 5 roles, GQA example), B1 (tiling: Q stays
  in smem, K/V stream).

### G. Structure, composition, portability

#### M23 — TileIO / TilePipeline / TileOp: separate data movement, coordination, compute
- **Mechanism:** A production kernel has three jobs that change for
  different reasons: **TileIO** moves tiles (TMA vs buffer loads, layout,
  vectorization), **TilePipeline** coordinates timing (mbarrier acquire/
  release, stage state), **TileOp** computes (MMA into TMEM vs registers).
  They share one data type, TileTensor (M24), so tiles pass between them
  without either side knowing the other's representation. Component
  boundaries are enforced by types, not convention: the load warp cannot
  issue MMA because TilePipeline does not expose that interface. In Mojo
  the pattern is enforced with context managers (`with` blocks) that
  make incorrect acquire/commit ordering unrepresentable — forgetting a
  commit is a silent hang in CUTLASS, a compile error in structured Mojo.
  Measured: rewriting the SM100 matmul in structured form cut code
  14,683 → 7,634 lines (-48%), main kernel 3,721 → 1,843 (-50%), at
  identical ~1770 TFLOPs. New kernels compose: conv2d needed only ~130
  lines of conv-specific code on top of the matmul infrastructure (vs an
  870-line CUTLASS kernel).
- **CUDA translation:** in raw CUDA, enforce the same split with small
  structs: a `Loader` (owns TMA/cp.async issue + mbarrier), a `Pipeline`
  (owns stage state + full/empty barrier objects, with acquire/release
  methods that pair by construction — e.g. RAII guard objects whose
  destructor commits), and a `MathOp` (owns the MMA primitive + TMEM/
  register accumulator lifecycle). Or use CUTLASS/CuTe, which already
  factors this way (`cute::TMA`, `cutlass::PipelineTmaAsync`,
  `cute::GMMA`). Either way: never let the load path touch the MMA
  barrier objects directly, and never hand-roll acquire/commit pairs in
  the loop body.
- **Arch:** all (a code-organization technique).
- **Applies to:** every multi-stage kernel in the repo; especially the
  GEMM/attention families where load/compute/store are currently tangled
  in one loop body. Also the recommended shape for new solutions.
- **Source:** S1 (motivation, CUTLASS comparison, line counts), S2
  (three pillars, complete pipeline listing).

#### M24 — TileTensor: layouts (shape + stride + swizzle) as compile-time objects
- **Mechanism:** A layout is shape + stride (`((1024,8):(8,1))` =
  row-major 1024×8) plus a swizzle component, because swizzle is not
  affine and cannot be folded into strides. Making the layout a
  first-class compile-time object means indexing, vectorization and
  correctness constraints are generated and checked, not handwritten:
  the compiler computes addresses from the layout and rejects a
  non-swizzled layout where a swizzled one is required, a wrong dtype,
  or a mismatched tile size — errors that in raw CUDA appear at runtime
  as wrong results at specific tile sizes only. The same layout algebra
  covers GMEM, SMEM and register tensors, and maps directly onto TMA
  descriptors. Thread→element mapping is expressed once
  (`vectorize[1,2]` + `distribute[row_major(8,4)](lane_id)`) and reused.
- **CUDA translation:** CuTe (`cute::Layout`, `cute::Swizzle`,
  `cute::make_tensor`, `cute::local_tile`) is the direct equivalent and
  is already the repo's natural choice for sm_90/sm_100 work; in raw
  CUDA without CuTe, centralize layout math in one `__device__` inline
  function per tensor (smem index function taking (row, col) → swizzled
  offset) and `static_assert` tile-size/dtype preconditions at the top
  of every kernel. Never recompute a swizzle inline at each access site.
- **Arch:** all.
- **Applies to:** every smem-tiled kernel; the layout helper is the
  single most reusable piece of code in the repo.
- **Source:** T1 (layouts/strides/swizzles, manual vs CuTe vs TileTensor
  load_tile, compile-time constraints), S2 (TileTensor section).

#### M25 — Composition: new kernels by swapping one component
- **Mechanism:** Two worked examples. **conv2d:** the matmul core is
  unchanged; only the TileIO loader changes to im2col addressing (the
  loader gathers the image patch into the A tile) plus the smem layout —
  ~130 lines of conv-specific code reusing the entire matmul pipeline,
  MMA warp context, epilogue, scheduler and output writer.
  **Block-scaled matmul (MXFP8-style):** operands are FP8 blocks with a
  per-block FP32 scale; the loader additionally fetches the scale tiles
  (a second, small TMA load alongside the operand tiles) and the MMA
  applies the scales — the pipeline, MMA and epilogue are the matmul's.
  The lesson: design each solution so the loader is separable from the
  math, and a new problem variant costs a loader, not a kernel.
- **CUDA translation:** for quantized GEMM problems, add a scale-tile
  load to the producer (small `cp.async.bulk` / vectorized load, staged
  in smem, fenced with M04) and apply scales in the epilogue (FP32
  multiply on the accumulator) or via scaled MMA where the arch supports
  it (sm_100 `tcgen05.mma` with block scaling / `wgmma` with scale
  factors; sm_90 `wgmma` FP8 with per-block scales in the epilogue).
  For conv problems, implement im2col in the loader only.
- **Arch:** loader-swap idea all; block-scaled MMA sm_100 (native),
  sm_90 (epilogue scaling), sm_121 (epilogue scaling).
- **Applies to:** conv2d problems, FP8/INT8 quantized GEMM, grouped GEMM
  (per-group loader), vit-patch-embedding (im2col-like patch extraction).
- **Source:** S3 (conv2d TileIO swap, block-scaled matmul diagram and
  scale loading).

#### M26 — Portability discipline: one interface, per-arch lowering
- **Mechanism:** The same structured kernel runs on Blackwell and on AMD
  MI300X because the three pillars hide the hardware: TileIO hides TMA
  vs buffer loads; TilePipeline hides mbarrier vs atomic counters;
  TileOp hides TMEM (explicit RAII lifecycle) vs registers
  (compiler-managed). What changes per platform is the *lowering* of
  each component, never the kernel's structure. The TileOp table (S2) is
  the model: NVIDIA `tcgen05.mma` takes operands direct from SMEM with
  explicit alloc/dealloc; AMD `mfma` needs operands in registers first
  with compiler-managed lifetimes — same conceptual interface (load
  fragments, compute MMA, store results), different resource lifecycle.
- **CUDA translation:** this is the repo's multi-arch rule restated with
  a mechanism: one kernel skeleton per problem, with the load primitive
  (M01 vs M02), MMA primitive (M05 vs M07) and sync primitive
  (mbarrier vs barrier) selected by `#if __CUDA_ARCH__` / template
  specialization — never by writing three separate kernels, and never by
  lowering everything to the weakest arch's feature set. The
  per-arch README columns already required by PERFORMANCE.md are where
  the lowering choices get recorded.
- **Arch:** all (it is the rule that organizes the others).
- **Applies to:** every problem in the repo, as the standing
  multi-arch requirement.
- **Source:** S4 (portability, AMD mapping), S2 (TileOp comparison
  table), S1 (framework size / platform support table).

### H. Measurement

#### M27 — Profile with ncu, and remember tensor cores can be slower
- **Mechanism:** Puzzle 33 profiles the same matmul two ways with
  `ncu --set full`: the tensor-core version took **13.9 ms** vs **1.62 ms**
  for the plain tiled version — 8.6× slower — despite issuing 1,048,576
  tensor-op instructions. The metrics explain why: DRAM throughput 72.5%
  (memory-bound) vs 1.7% (compute-bound), occupancy 26.3% vs 66.7%
  (68 vs 38 registers/thread), L2 hit rate 29.7% vs 96.9%, SM active
  83.7% vs 98.0%. The tensor-core version was memory-bound, occupancy-
  limited and cache-hostile. The post's conclusion: "raw hardware
  capability doesn't guarantee better performance" — systematic
  optimization (tiling, pipelining, occupancy, locality) matters more
  than using the newest API. The same lesson is in B2's kernel 4: TMA +
  stmatrix alone was 0.7% slower; NCU showed compute and memory
  throughput both low, i.e. the kernel was latency-bound, not
  throughput-bound — only pipelining fixed it.
- **CUDA translation:** for every solution, record in the transcript:
  kernel duration, SM active %, DRAM throughput %, occupancy %, L2 hit
  rate, registers/thread, and (for tensor-core variants) tensor-op
  instruction count. `ncu --set full --metrics sm__cycles_elapsed.avg,
  smsp__cycles_active.avg.pct_of_peak_sustained_elapsed,
  dram__throughput.avg.pct_of_peak_sustained_elapsed,
  smsp__inst_executed_pipe_tensor_op_hmma.sum` is the exact command
  from the puzzle. If a tensor-core variant is slower than the scalar
  baseline, the metrics above say why — fix the bottleneck they name,
  don't add more tensor cores.
- **Arch:** all (ncu works on GB10 too).
- **Applies to:** every problem — this is the measurement discipline
  PERFORMANCE.md already requires; the puzzle gives the concrete metric
  set and the cautionary numbers.
- **Source:** Z33 (profiling section, results table, "why is Tensor
  Core slower"), B2 (kernel 4 NCU analysis).

## Per-arch availability matrix

| Technique | sm_90 (H100/H200) | sm_100 (B200) | sm_121 (GB10) |
|-----------|-------------------|---------------|---------------|
| M01 TMA bulk loads | yes | yes | **no** → M02 |
| M02 cp.async / vectorized loads | yes | yes | **yes (the load path)** |
| M03 TMA store + stmatrix | yes | yes | partial (stmatrix*, no TMA store) |
| M04 fence.proxy.async | yes | yes | N/A |
| M05 tcgen05 + TMEM | no | yes | no |
| M06 tcgen05.ld fragment map | no (fragments already in regs) | yes | N/A (same idea on mma.sync fragments) |
| M07 WGMMA / mma.sync | WGMMA yes | WGMMA yes (slower than tcgen05) | mma.sync yes |
| M08 2SM MMA | no | yes | no (no clusters) |
| M09 warp fragment model | yes | yes | yes |
| M10 smem swizzle | yes | yes | yes (highest value here) |
| M11 block swizzle | yes | yes | yes |
| M12 warp specialization | yes | yes | yes (barrier form) |
| M13 multi-stage pipeline | yes | yes | yes |
| M14 double-buffered output | smem/reg form | TMEM form + smem form | smem/reg form |
| M15 ping-pong schedule | yes | yes | yes |
| M16 two-level pipelining | yes (async) | yes (async) | yes (emulated) |
| M17 persistent kernel | yes | yes | yes |
| M18 CLC | no → M17 | yes | no → M17 |
| M19 shape-aware autotune | yes | yes | yes |
| M20 online softmax | yes | yes | yes |
| M21 FA3/FA4 schedules | FA3 | FA4 | graph thinking + mma.sync |
| M22 dual-Q / GQA sharing | GQA yes | both | GQA yes |
| M23 TileIO/Pipeline/Op split | yes | yes | yes |
| M24 layout algebra / CuTe | yes | yes | yes |
| M25 loader-swap composition | yes | yes | yes |
| M26 per-arch lowering | yes | yes | yes |
| M27 ncu profiling | yes | yes | yes |

\* stmatrix on sm_121: stmatrix is sm_90+ ISA and is expected to be
available, but verify with a compile check on the GB10 before relying on
it in a sm_121 variant.

## No CUDA equivalent / no equivalent on a given arch

- **CLC (M18):** no equivalent on sm_90 or sm_121. Use the M17 software
  scheduler (atomic work queue) instead; it captures most of the win.
- **TMEM / tcgen05 (M05, M06, M14-TMEM form):** no equivalent on sm_90
  or sm_121. sm_90 keeps accumulators in registers (WGMMA); sm_121 in
  registers (mma.sync). The cost is register pressure limiting pipeline
  depth — compensate with smaller tiles or fewer stages.
- **2SM MMA (M08):** no equivalent on sm_90 or sm_121 (needs clusters +
  tcgen05). Skip; the pipelining win (M13) is 10× larger anyway.
- **TMA (M01, M03-store, M04):** no equivalent on sm_121. Use M02
  (`cp.async` / `float4`) with the identical pipeline skeleton.
- **Mojo's compile-time pipeline safety (S1/S2 `with` blocks):** no direct
  CUDA equivalent — a forgotten `commit` is a silent hang in CUTLASS and
  in raw CUDA. Approximate it with RAII guard objects (M23) and with
  the dependency-graph discipline (M21). This is a tooling gap, not a
  performance gap.
- **Mojo `kbench` autotuner (M19):** no built-in CUDA equivalent; the
  repo's own bench harness + transcript sweep is the replacement.
- **Constraint-solver schedule derivation (P1 Part 2/3, not yet published
  in the posts read):** no CUDA equivalent. Hand-derive the schedule
  from the dependency graph (M21) instead.

## Which LeetGPU families each technique hits hardest

| Family (examples in repo) | First techniques to apply |
|---------------------------|---------------------------|
| GEMM / matmul, grouped-gemm, block-scaled matmul | M01/M02, M05/M07, M10, M11, M12, M13, M14, M17, M19 |
| Attention (varlen-causal, attention-with-sinks, softmax-attention-backward, fused-qkv-rope-kv-cache-update, decaying-causal) | M20, M21, M22, M16, M13, M01/M02, M10 |
| Conv2d, vit-patch-embedding | M25 (loader swap), M13, M10, M11 |
| Quantized GEMM (FP8/INT8, block-scaled) | M25 (scale loading), M05/M07, M13, M10 |
| Reductions / scans (gae-reverse-scan, ssm-selective-scan, softmax) | M13 (streaming pipeline), M10, M23 |
| Elementwise (vector-addition, relu/sigmoid/silu) | M11 (L2), M19; tensor cores do not help — see M27 |
| All families | M23, M24, M26, M27, M19 |

## Notes and gaps

- **Part 3 tail (Kernel 7 detail):** the re-read of B3's final section
  failed on a fetcher error (invalid line offset), so Kernel 7's
  line-level mechanism above is summarized from B4's recap table and
  B3's framing rather than B3's own text. The numbers (1493.0 TFLOPs,
  84.7%) and the mechanism (double-buffered output overlaps C write-out
  with next-tile MMA) are confirmed in B4; only the code-level detail
  is second-hand.
- **Software Pipelining Parts 2–3** (constraint solver, Mojo
  implementation) were referenced by P1 as forthcoming and were not
  available to read; M21 covers only what Part 1 establishes. If Parts
  2–3 appear, they are worth a follow-up digest for the solver-derived
  schedule technique.
- **TileTensor Part 2** (language features behind the design) was not
  read — it is Mojo language design, not GPU technique, and adds nothing
  to the CUDA translations here.
- **Numbers are Modular's, on B200, 4096^3 BF16.** They transfer to our
  archs as *ratios between techniques* (pipelining ≈ 4× over unpipelined
  tensor cores; swizzle ≈ 2× on smem-bound kernels), not as absolute
  TFLOPs — re-measure per arch, per problem, per the standing
  PERFORMANCE.md rule.
- **Precedence vs the other digests:** where this digest and
  `GPU_TECHNIQUES.md` disagree on a hardware fact, `GPU_TECHNIQUES.md`
  was verified against NVIDIA sources and wins (notably the B200 L2
  figure — see the arch-legend note). Where this digest and
  `cuda-for-llms-techniques.md` overlap (online softmax, pipelining,
  WGMMA+TMA), the two agree; this digest adds the Modular-specific
  mechanisms (2SM, CLC, TMEM circular buffer, block swizzle, ping-pong,
  structured-kernel organization) that the book does not cover.
