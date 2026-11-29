# GPU Optimization Techniques — General Reference

**Scope:** every GPU optimization technique a CUDA kernel author should know,
organized by category, with per-architecture availability for the three targets
that matter here: **sm_90 Hopper (H100/H200)**, **sm_100 Blackwell DC (B200)**,
**sm_121 Blackwell consumer (GB10, DGX Spark)**. Numbered **G01–G83** for
reference. This is the *general* companion to the LeetGPU-focused
`OPTIMIZATION_TRICKS.md` (T01–T50); entries cross-reference it as `(→ Tnn)`
where a trick is the LeetGPU-specific form of the technique. The two docs do
not duplicate each other: T01–T50 is *what to do for LeetGPU problems*,
this doc is *what the technique is, when it applies, and where it exists*.

**How to use it:** start from the roofline (G78) to find the binding
constraint, then work the categories in the order of the checklist at the end.
Do not apply techniques blindly — every entry states when it does *not* apply.

**Conventions:** ✓ = available / full support. ◐ = partial, limited, or
needs a fallback path. ✗ = not available on that architecture. Peak numbers
are dense (no sparsity) unless marked "sparse". "Typical impact" figures are
orders of magnitude from published work, not guarantees; measure on your box.

## Corrections to OPTIMIZATION_TRICKS.md (verified 2026-11-28)

Two hardware facts in the base doc are wrong and are corrected here:

1. **GB10 tensor cores: 4 per SM (192 total), not 1 per SM.** NVIDIA's GB10
   (48 SMs, 6,144 CUDA cores, 192 fifth-gen tensor cores) and the Hot Chips
   2025 GB10 presentation confirm 4 tensor cores per SM. The qualitative
   point stands — GB10 tensor throughput is far below B200 (48 SMs vs 148,
   lower clocks, warp-level `mma.sync` instead of `wgmma`/`tcgen05`) — but
   the per-SM count is 4, not 1.
2. **GB10 L2 is 24 MB (GPU L2), plus a 16 MB system-level cache** shared
   with the CPU — not "~16 MB SLC" alone. Both figures matter: the 24 MB L2
   is the GPU's last-level cache; the 16 MB SLC sits above it in the
   coherent fabric.
3. **B200 memory: 180 GB usable at 7.7 TB/s on HGX B200** (192 GB physical;
   186 GB at 8 TB/s in the GB200 Grace Blackwell Superchip). The base doc's
   "7.7 TB/s, 180 GB" is the HGX figure and is correct; the 192 GB figure
   is the physical capacity. **B200 L2 is 126 MB total across two 63 MB
   partitions** — the base doc's 126 MB is correct; spec aggregators that
   list 50 MB are wrong (that is the H100's L2).

## Architecture reference

| | sm_90 Hopper H100 | sm_90 Hopper H200 | sm_100 Blackwell B200 | sm_121 Blackwell GB10 |
|---|---|---|---|---|
| SMs | 132 | 132 | 148 | 48 |
| CUDA cores | 16,896 | 16,896 | 18,944 | 6,144 |
| Tensor cores (5th gen on Blackwell, 4th on Hopper) | 528 (4/SM) | 528 (4/SM) | 592 (4/SM) | 192 (4/SM) |
| FP32 vector | 67 TFLOPS | 67 TFLOPS | ~74 TFLOPS | 31 TFLOPS |
| FP16/BF16 tensor, dense | 989 TFLOPS | 989 TFLOPS | 2,250 TFLOPS | — (see FP4) |
| FP8 tensor, dense | 1,979 TFLOPS | 1,979 TFLOPS | 4,500 TFLOPS | — (see FP4) |
| FP4 tensor, dense | — | — | 9,000 TFLOPS | ~500 TFLOPS (1,000 sparse, published) |
| Memory | 80 GB HBM3, 3.35 TB/s | 141 GB HBM3e, 4.8 TB/s | 180 GB usable HBM3e, 7.7 TB/s (192 GB phys.) | 128 GB LPDDR5X unified, 273 GB/s |
| L2 | 50 MB | 50 MB | 126 MB (2× 63 MB) | 24 MB + 16 MB SLC |
| Shared mem / SM | 228 KB (227 KB/block max) | 228 KB | 228 KB (227 KB/block max) | 128 KB (99 KB/block max) |
| Max warps / SM | 64 | 64 | 64 | 48 |
| Max threads / SM | 2,048 | 2,048 | 2,048 | 1,536 |
| TMEM | — | — | 256 KB/SM | — |
| Registers / SM | 64K × 32-bit | 64K × 32-bit | 64K × 32-bit | 64K × 32-bit |
| Tensor-core instruction | `wgmma.mma_async` (warpgroup) | `wgmma.mma_async` | `tcgen05.mma` (1 thread, TMEM acc.) | `mma.sync` warp-level ("supermma") |
| TMA | v1 + multicast | v1 + multicast | v2 + multicast | yes, **no multicast** |
| Clusters / DSMEM | ≤16 CTAs (portable ≤8) | ≤16 CTAs | ≤16 CTAs (portable ≤8) | **1×1×1 only, no DSMEM** |
| Build target | `sm_90a` for arch features | `sm_90a` | `sm_100a` | `sm_121` (`sm_121f` for mxf4) |
| TDP | 700 W | 700 W | 1,000 W | 140 W (SoC) |

**Note on sm_120:** the consumer Blackwell parts in RTX 50-series cards
(sm_120, e.g. RTX 5090: 170 SMs, 128 KB smem/SM, 48 warps/SM) share the
sm_121 instruction set — `mma.sync` only, no WGMMA/tcgen05/TMEM, no clusters.
Techniques marked for sm_121 apply to sm_120 as well unless stated otherwise;
only the resource counts differ.

**The one fact that changes everything:** "Blackwell" is two architectures.
sm_100 (datacenter) and sm_121/sm_120 (consumer) have different tensor-core
instructions, different smem budgets, and different cluster support. Code
written for one does not run on the other; guard per-arch paths with
`#if __CUDA_ARCH__` (`900`, `1000`, `1210`).

## Capability matrix

✓ full · ◐ partial / limited / verify · ✗ not available · — not applicable

| Technique | sm_90 Hopper | sm_100 Blackwell | sm_121 GB10 |
|---|---|---|---|
| G01 Vectorized I/O (16 B; 32 B on Blackwell) | ✓ | ✓ | ✓ |
| G02 Coalescing | ✓ | ✓ | ✓ |
| G03 Read-only cache (`__ldg`, `__ldcs`, `__ldlu`) | ✓ | ✓ | ✓ |
| G04 L2 persistence / access-policy window | ✓ | ✓ | ◐ |
| G05 Cache hints / eviction policy | ✓ | ✓ | ✓ |
| G06 Narrow storage & in-memory compression | ✓ | ✓ | ✓ |
| G07 Reuse vs reload (recompute trade-off) | ✓ | ✓ | ✓ |
| G08 Alignment & tail handling | ✓ | ✓ | ✓ |
| G09 Layout: SoA vs AoS, partition camping | ✓ | ✓ | ✓ |
| G10 L2-friendly access ordering | ✓ | ✓ | ✓ |
| G11 Shared-memory tiling | ✓ | ✓ | ✓ |
| G12 Swizzling (XOR / 128 B) | ✓ | ✓ | ✓ |
| G13 Bank-conflict elimination | ✓ | ✓ | ✓ |
| G14 Multi-stage pipelining / double buffering | ✓ | ✓ | ✓ |
| G15 Smem carveout control | ✓ | ✓ | ✓ |
| G16 `ldmatrix` / `stmatrix` fragments | ✓ | ✓ | ✓ |
| G17 Register spill to shared memory (CUDA 13) | ✗ | ✓ | ✓ |
| G18 Register tiling (no smem) | ✓ | ✓ | ✓ |
| G19 Occupancy | ✓ | ✓ | ✓ |
| G20 Block / warp sizing | ✓ | ✓ | ✓ |
| G21 `__launch_bounds__` / `maxnreg` | ✓ | ✓ | ✓ |
| G22 Persistent kernels + work queues | ✓ | ✓ | ✓ |
| G23 Wave quantization / tail effect | ✓ | ✓ | ✓ |
| G24 Grid-stride loops | ✓ | ✓ | ✓ |
| G25 Register-pressure management | ✓ | ✓ | ✓ |
| G26 Dynamic smem sizing | ✓ | ✓ | ✓ |
| G27 Instruction-level parallelism (ILP) | ✓ | ✓ | ✓ |
| G28 Loop unrolling | ✓ | ✓ | ✓ |
| G29 Predication vs branching | ✓ | ✓ | ✓ |
| G30 Warp shuffles | ✓ | ✓ | ✓ |
| G31 Ballot / vote / match | ✓ | ✓ | ✓ |
| G32 Fast math (`--use_fast_math`) | ✓ | ✓ | ✓ |
| G33 Integer arithmetic discipline | ✓ | ✓ | ✓ |
| G34 Packed math / DPX (`half2`, `__dp4a`) | ✓ | ✓ | ✓ |
| G35 Divergence elimination | ✓ | ✓ | ✓ |
| G36 `mma.sync` warp tensor cores | ✓ | ✓ | ✓ |
| G37 WGMMA (warpgroup MMA) | ✓ | ✗ | ✗ |
| G38 `tcgen05` + TMEM | ✗ | ✓ | ✗ |
| G39 2-SM cooperative MMA | ✗ | ✓ | ✗ |
| G40 FP8 tensor cores (E4M3/E5M2) | ✓ | ✓ | ✓ |
| G41 FP4 / NVFP4 / MX block scaling | ✗ | ✓ | ◐ (`sm_121f`, mxf4 only) |
| G42 TF32 / 3×TF32 | ✓ | ✓ | ✓ |
| G43 2:4 structured sparsity | ✓ | ✓ | ◐ (verify on HW) |
| G44 Accumulator placement (regs vs TMEM) | ✓ | ✓ | ✓ |
| G45 `cp.async` (Ampere async copy) | ✓ | ✓ | ✓ |
| G46 TMA (bulk tensor copy) | ✓ | ✓ | ✓ |
| G47 `mbarrier` async completion | ✓ | ✓ | ✓ |
| G48 Warp specialization (producer/consumer) | ✓ | ✓ | ◐ |
| G49 `setmaxnreg` per-warp reg budgets | ✓ | ✓ | ◐ (verify; doc'd sm_90a/sm_100a) |
| G50 Thread-block clusters + DSMEM | ✓ | ✓ | ✗ (1×1×1 only) |
| G51 TMA multicast | ✓ | ✓ | ✗ |
| G52 PDL (programmatic dependent launch) | ✓ | ✓ | ✓ |
| G53 `elect.sync` single-thread issue | ✓ | ✓ | ✓ |
| G54 `fence.proxy.async` | ✓ | ✓ | ✓ |
| G55 Cluster Launch Control (CLC) | ✗ | ✓ | ✗ |
| G56 `cp.async.bulk` 1-D bulk copy | ✓ | ✓ | ✓ |
| G57 Operator fusion | ✓ | ✓ | ✓ |
| G58 Split-K | ✓ | ✓ | ✓ |
| G59 Stream-K | ✓ | ✓ | ✓ |
| G60 Tile scheduling / rasterization (L2 swizzle) | ✓ | ✓ | ✓ |
| G61 Online softmax / FlashAttention | ✓ | ✓ | ✓ |
| G62 Decoupled look-back scan | ✓ | ✓ | ✓ |
| G63 Mixed-precision strategy | ✓ | ✓ | ✓ |
| G64 In-kernel quantization / dequantization | ✓ | ✓ | ✓ |
| G65 Sparsity (algorithmic) | ✓ | ✓ | ✓ |
| G66 Recompute vs store | ✓ | ✓ | ✓ |
| G67 Algorithm choice (Winograd / FFT / im2col) | ✓ | ✓ | ✓ |
| G68 Epilogue design (TMA store, fused tail) | ✓ | ✓ | ✓ |
| G69 Grouped / batched decomposition | ✓ | ✓ | ✓ |
| G70 Streams & concurrency | ✓ | ✓ | ✓ |
| G71 CUDA Graphs | ✓ | ✓ | ✓ |
| G72 Launch-overhead reduction | ✓ | ✓ | ✓ |
| G73 Pinned memory + async H2D/D2H | ✓ | ✓ | ◐ (unified mem; no PCIe copy) |
| G74 Unified-memory hints (`cudaMemAdvise`) | ✓ | ✓ | ◐ (native unified mem) |
| G75 Multi-GPU (NCCL / NVLink / P2P) | ✓ | ✓ | ✓ |
| G76 Launch attributes (cluster, PDL, maxnreg) | ✓ | ✓ | ✓ |
| G77 Avoiding device synchronization | ✓ | ✓ | ✓ |
| G78 Roofline model | ✓ | ✓ | ✓ |
| G79 Nsight Compute metrics | ✓ | ✓ | ✓ |
| G80 SASS inspection | ✓ | ✓ | ✓ |
| G81 Nsight Systems (host / launch gaps) | ✓ | ✓ | ✓ |
| G82 Benchmarking discipline | ✓ | ✓ | ✓ |
| G83 Occupancy calculator / analysis | ✓ | ✓ | ✓ |

---

# 1. Memory movement (global memory)

The memory system is the bottleneck for most kernels. DRAM bandwidth is the
hard ceiling: H100 3.35 TB/s, B200 7.7 TB/s, GB10 273 GB/s. A kernel that
moves more bytes than the roofline allows cannot be fixed by any compute
trick. Work this category first for every memory-bound kernel.

### G01 — Vectorized I/O: 16-byte (and 32-byte) loads/stores
- **What:** load/store 16 bytes per thread per instruction (`float4`,
  `uint4`, `half4`, `__ldg` of a vector type) instead of four 32-bit loads.
  One 128-bit load per thread instead of four scalar loads: 4× fewer load
  instructions, full use of each 32-byte sector, and automatic coalescing
  when threads are consecutive. CUDA 13.0 adds 32-byte-aligned vector types
  for Blackwell (`__align__(32)`); use them where the arch supports them.
  (→ T27)
- **Applies:** every memory-bound kernel — elementwise, reductions, scans,
  transpose, norms, GEMM global loads. The first optimization for any
  bandwidth-bound problem.
- **Does not apply:** gather/scatter patterns with irregular indices;
  data that is not contiguous in memory; sizes where the vector width
  exceeds the natural element (e.g. 3-channel data without padding).
- **Arch:** sm_90 ✓ · sm_100 ✓ (32 B types) · sm_121 ✓ (32 B types).
- **Impact:** 1.5–3× on bandwidth-bound kernels; up to 4× fewer load
  instructions. Often the entire win on elementwise problems.

### G02 — Coalescing: warp-wide contiguous access
- **What:** the 32 threads of a warp should touch consecutive addresses so
  the hardware coalesces them into the minimum number of 32-byte sectors
  (a 128-byte cache line = 4 sectors). A fully coalesced warp load moves
  128 bytes in 4 sectors; a fully strided load (thread *i* reads address
  *i*×128) moves 32 sectors for the same 128 bytes of useful data — 8× the
  traffic, and up to 32× in the worst case.
- **Applies:** every global access. The prerequisite for G01 to help.
- **Does not apply:** genuinely random access (hash tables, graph
  traversal) — there, minimize the *number* of accesses instead (G07) or
  restructure the data layout (G09).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** up to 8–32× on pathological access patterns; typically the
  difference between 10% and 90% of peak bandwidth.

### G03 — Read-only data cache: `__ldg`, `__ldcs`, `__ldlu`, `__ldcv`
- **What:** load intrinsics that route through the read-only/texture path
  and control eviction: `__ldg` (read-only, may stay cached),
  `__ldcs` (streaming — evict first, do not pollute L2), `__ldlu`
  (evict last — keep as long as possible), `__ldcv` (volatile, bypass
  cache). `__restrict__` on pointers lets the compiler emit `LDG`
  automatically for data it can prove is read-only.
- **Applies:** weights read by every CTA (`__ldg`/`__ldlu`); streaming
  input read once (`__ldcs`); data written by another kernel that must not
  be stale (`__ldcv`).
- **Does not apply:** data written by the same kernel (use normal loads);
  on modern architectures the compiler already uses the read-only path for
  `__restrict__` pointers, so explicit `__ldg` is often a no-op — check
  SASS (G80).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 5–20% from keeping hot weights resident and streaming data
  out of the way; larger when the working set is near the L2 size.

### G04 — L2 persistence: access-policy window
- **What:** reserve a fraction of L2 as *persisting* cache for a chosen
  address range (`cudaStreamSetAttribute` with
  `cudaStreamAttributeAccessPolicyWindow`, `hitProp =
  cudaAccessPropertyPersisting`, `hitRatio`). Up to 75% of L2 can persist
  on sm_90/sm_100. Data in the window is not evicted by streaming traffic.
  (→ T40)
- **Applies:** weights reused across many CTAs (GEMM B matrix, convolution
  filters, attention K/V across query blocks) when the working set fits the
  persisting fraction.
- **Does not apply:** working set larger than the persisting fraction
  (oversubscription evicts everything); streaming data; GB10, where the L2
  is small and shared with the CPU — the persisting window is usually not
  worth it there.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (small L2, shared with CPU).
- **Impact:** 10–30% on large GEMMs/attention when the reused tensor fits
  in the persisting fraction; ~0 when it does not.

### G05 — Cache hints and eviction policy on individual accesses
- **What:** per-access cache modifiers in PTX/`. Target` syntax and the
  `cuda::access_property` API: `.cg` (cache at L2 only, bypass L1),
  `.cs` (streaming, evict-first), `.lu` (last-use, evict-last), `.cv`
  (volatile), `.nc` (non-coherent). `cuda::access_property` with
  `cuda::access_property::persisting` / `::streaming` on a memory range,
  and `createpolicy.fractional.L2::evict_first/last` for policy objects
  attached to loads/stores.
- **Applies:** fine-grained control when different tensors in one kernel
  want different treatment — e.g. streaming A while persisting B.
- **Does not apply:** when the default policy is already right; hints are
  advisory and the hardware may ignore them under pressure.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** usually 0–10%; the win is in combination with G04, not alone.

### G06 — Narrow storage and in-memory compression
- **What:** store data in the narrowest type the numerics allow
  (FP8/BF16/FP16 instead of FP32; INT8/INT4 for quantized weights) and
  widen on load; or compress in memory (bit-packing, delta encoding,
  run-length, block-scaled formats) and decompress in registers/smem.
  This is a *bandwidth* technique, not a compute technique: halving the
  bytes halves the time for a bandwidth-bound kernel.
- **Applies:** weights and activations in inference-style kernels;
  quantized matmul (INT4/INT8/FP8 inputs); any kernel where the data is
  exactly representable in the narrow type.
- **Does not apply:** where the spec demands FP32 accuracy end-to-end;
  where the decompression cost exceeds the bandwidth saved (measure).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (narrow types differ per arch:
  FP4 only sm_100/sm_121f, see G41).
- **Impact:** 2× bandwidth for FP32→FP16, 4× for FP32→FP8; the same factor
  in wall time for bandwidth-bound kernels.

### G07 — Reuse vs reload: recompute instead of re-reading
- **What:** when a value is needed twice, either keep it in registers/smem
  (reuse) or recompute it from cheap inputs (recompute). The trade is
  arithmetic vs bytes: on bandwidth-starved hardware (GB10, 273 GB/s)
  recompute usually wins; on compute-starved shapes, reuse wins. The
  classic case is attention scores (recompute S = QK^T per block in
  FlashAttention rather than storing NxN) and activation checkpointing in
  training (recompute activations in backward instead of storing them).
- **Applies:** any kernel where an intermediate is consumed more than
  once, or where storing it costs more traffic than recomputing it.
- **Does not apply:** when the recompute is itself expensive (transcendentals,
  divisions) or when the intermediate is large and cheap to keep on-chip.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (matters most on GB10).
- **Impact:** removes entire read+write passes over intermediates; often
  1.5–2× on fused kernels.

### G08 — Alignment and tail handling
- **What:** vectorized loads (G01) require 16-byte (or 32-byte) alignment.
  `cudaMalloc` guarantees 256-byte alignment for the base pointer, but
  row starts inside a tensor may be misaligned. Handle the general case
  with a scalar prologue until the first aligned address, a vectorized
  main loop, and a scalar tail — or pad rows to a multiple of the vector
  width. A wrong tail is the most common correctness bug in hand-written
  kernels.
- **Applies:** every kernel using G01 on tensors whose rows are not
  multiples of 4 (or 8) elements.
- **Does not apply:** when sizes are statically known multiples of the
  vector width — then the tail is dead code and should be compiled out.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** correctness, not speed — but a misaligned `float4` load
  faults, and a missing tail silently drops data.

### G09 — Data layout: SoA vs AoS, partition camping
- **What:** store data structure-of-arrays (one array per field) rather
  than array-of-structures (one struct per element) so that a warp's
  threads read consecutive addresses (G02). Pad rows to avoid *partition
  camping*: when many CTAs hit the same DRAM partitions simultaneously,
  bandwidth collapses; padding the leading dimension by a small odd amount
  spreads accesses across partitions.
- **Applies:** any kernel reading multi-field data; GEMM/attention with
  padded leading dimensions; strided access patterns.
- **Does not apply:** when the data layout is fixed by an external format
  (then fix it at the load boundary — transpose once into smem, G11).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** SoA vs AoS can be 2–8× on field-wise access; partition
  camping fixes are typically 10–30% on large strided kernels.

### G10 — L2-friendly access ordering (temporal locality)
- **What:** order the work so that data reused across CTAs is reused
  *soon*, while it is still in L2. The same total traffic with good
  temporal locality hits L2 instead of DRAM. Concretely: group CTAs that
  share a tile (G60), stream data that is used once (G03 `__ldcs`),
  and keep the working set under the L2 size when possible.
- **Applies:** GEMM, conv, attention — anything with reuse across CTAs.
- **Does not apply:** pure streaming kernels with no reuse (there is
  nothing to keep resident).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (L2 sizes differ: 50 MB /
  126 MB / 24 MB — group sizes must shrink accordingly).
- **Impact:** 10–30% on large GEMMs; on GB10 the small L2 makes this
  the difference between hitting DRAM every time or not.

---

# 2. Shared memory

Shared memory is the on-chip scratchpad: ~19 TB/s aggregate bandwidth per SM
(vs 3.35 TB/s DRAM on H100), ~30-cycle latency, explicitly managed. It is
where tiling, staging, and inter-thread exchange happen. Budgets differ
sharply: 228 KB/SM on sm_90/sm_100, 128 KB/SM on sm_121 (99 KB per block).

### G11 — Shared-memory tiling (staging)
- **What:** load a tile of global data into smem once, then have many
  threads read it many times from smem. The reuse factor is the point: a
  128×128 FP16 GEMM tile reads 128×64×2 elements from DRAM per K-step and
  reuses each from smem 128 times. Tile size is bounded by the smem budget
  (G26) and the pipeline depth (G14).
- **Applies:** GEMM, conv (im2col tiles or direct conv with halos),
  attention (Q/K/V tiles), stencil (halo regions), any kernel with data
  reuse inside a block.
- **Does not apply:** pure streaming kernels with reuse factor 1 — staging
  through smem adds a copy for no benefit.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (smaller tiles: 64×64/128×64).
- **Impact:** the reuse factor is the speedup: 10–100× less DRAM traffic
  for tiled GEMM vs naive.

### G12 — Swizzling: XOR-permuted smem layout
- **What:** permute smem addresses with an XOR so that threads in a warp
  hit different banks: `swizzled_col = col ^ ((row >> 3) & 7)` (CUTLASS
  `Swizzle<3,4,3>` for 128 B swizzle). The swizzle must be an involution
  (apply twice = identity) so loads read the right element. For TMA and
  MMA, the swizzle is declared in the tensor-map / MMA descriptor — the
  two must match or data corrupts silently. (→ T28)
- **Applies:** any smem staging; mandatory for WGMMA/tcgen05 operand
  layouts and for `ldmatrix` (which has hardware 128 B/64 B/32 B swizzle
  modes).
- **Does not apply:** smem used as a flat scratchpad with warp-uniform
  access (no conflicts possible); register-resident data.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes up to 32× slowdown from bank conflicts on the
  affected accesses; typically 10–40% of tiled-kernel time.

### G13 — Bank-conflict elimination (beyond swizzle)
- **What:** smem has 32 banks × 4 bytes. A warp reading 32 words from the
  same bank serializes 32-way. Fixes: swizzle (G12), pad rows by one
  element (a 32×32 FP32 tile padded to 33 columns), broadcast (all threads
  reading the same address is free — one broadcast, not a conflict), and
  vectorized smem access (one thread reading 4 banks at once counts as one
  access per bank group). Diagnose with `ncu`: `l1tex__data_bank_conflicts`.
- **Applies:** transpose, reductions through smem, any strided smem access.
- **Does not apply:** access patterns that are already conflict-free
  (consecutive addresses across the warp).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** up to 32× on the conflicting access; a padded transpose is
  typically 2–4× faster than an unpadded one.

### G14 — Multi-stage pipelining / double buffering
- **What:** while the math units consume stage *i*, the load units fill
  stage *i+1*. A ring buffer of N smem stages (2 = double buffer, 3–5 for
  GEMM on sm_90/sm_100, 2–3 on sm_121) with a completion object per stage
  (`mbarrier`, G47, or `cp.async` groups, G45). Prologue loads stages
  0..N−2; main loop waits, computes, and issues the next load; epilogue
  drains. (→ T03, T30)
- **Applies:** any loop over K / sequence / tiles — the standard GEMM and
  attention structure.
- **Does not apply:** kernels with no loop over staged data; when smem is
  too small for even 2 stages (shrink the tile instead).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** the difference between a kernel that stalls on every load
  and one that runs at tensor-pipe rate; typically 1.5–3× over
  single-buffer staging.

### G15 — Smem carveout control
- **What:** L1 and smem share one physical store per SM. `cudaFuncSetAttribute`
  with `cudaFuncAttributePreferredSharedMemoryCarveout` selects the split
  (0/8/16/32/64/100/132/164/196/228 KB on sm_90/sm_100; up to 128 KB on
  sm_121). More smem means less L1 — the right split depends on whether
  the kernel reuses data through L1 or stages it explicitly through smem.
- **Applies:** kernels that opt into >48 KB dynamic smem (which requires
  the carveout to be set); kernels with heavy L1 reuse that want the
  opposite.
- **Does not apply:** kernels using ≤48 KB smem (default carveout is fine).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** enabling a large carveout is a prerequisite for large tiles
  (without it the launch fails or silently caps smem); the L1/smem trade
  itself is usually ±5–10%.

### G16 — `ldmatrix` / `stmatrix`: fragment loads and stores
- **What:** `ldmatrix` loads an 8×8 matrix fragment from smem directly
  into registers in the layout `mma.sync` expects — one instruction
  instead of a dozen scalar loads plus shuffles. `stmatrix` does the
  reverse for the epilogue (registers → smem, then TMA store). Both
  understand the hardware swizzle modes (G12).
- **Applies:** every `mma.sync` GEMM/attention kernel (sm_121's main path,
  and the fallback path on sm_90/sm_100).
- **Does not apply:** `wgmma`/`tcgen05` paths, which read operands
  directly from smem and never materialize register fragments.
- **Arch:** sm_90 ✓ · sm_100 ✓ (for `mma.sync` paths) · sm_121 ✓.
- **Impact:** removes the address-arithmetic and shuffle overhead of
  manual fragment loads; typically 5–15% of a small-tile GEMM.

### G17 — Register spill to shared memory (CUDA 13.0)
- **What:** CUDA 13.0 lets the compiler spill registers to **shared
  memory** instead of local (DRAM-backed) memory — roughly 10× lower
  spill latency. It is automatic when spilling is unavoidable, but it
  consumes smem budget, so it competes with tiling (G11). Check with
  `nvcc --ptxas-options=-v` (spill counts) and `ncu`. (→ T26)
- **Applies:** kernels whose accumulator/register footprint slightly
  exceeds the register file (large tiles, deep unrolls on sm_121 where
  accumulators live in registers).
- **Does not apply:** as a design point — prefer reducing live registers
  first (`__launch_bounds__`, G21; smaller tiles). Treat smem-spill as a
  safety net.
- **Arch:** sm_90 ✗ · sm_100 ✓ · sm_121 ✓ (CUDA 13+; verify with
  `ptxas -v` — spills to smem must actually appear).
- **Impact:** a spilling kernel can be 2–5× faster spilling to smem than
  to local memory; still slower than not spilling at all.

### G18 — Register tiling: skip smem entirely
- **What:** keep the working set in registers and exchange data between
  threads with warp shuffles (G30) instead of staging through smem. A
  warp can hold a 32×32 FP32 tile in registers (32 regs/thread). This
  removes smem traffic, bank conflicts, and barriers entirely — at the
  cost of register pressure.
- **Applies:** small tiles, reductions, scans, elementwise chains, and
  kernels where the reuse pattern is warp-local.
- **Does not apply:** tiles larger than the register file; data shared
  across warps (needs smem or global).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes all smem latency and sync overhead for warp-local
  work; often 1.2–2× over an smem-staged version of the same small tile.

---

# 3. Execution and occupancy

Occupancy is not a goal, it is a means: enough resident warps to hide
latency. The right occupancy is "enough warps to saturate the bottleneck"
(G79), not 100%.

### G19 — Occupancy: enough warps to hide latency
- **What:** occupancy = active warps per SM ÷ maximum warps per SM
  (64 on sm_90/sm_100, 48 on sm_121). Each warp that stalls on a load
  lets another warp issue. Memory-bound kernels want high occupancy
  (many warps, small tiles, few registers); compute-bound kernels trade
  occupancy for tile size and registers. Measure with
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, not by guessing.
  (→ T29)
- **Applies:** every kernel — as a diagnostic, not a target.
- **Does not apply:** as a maximization goal. Chasing 100% occupancy on a
  GEMM usually loses to a larger tile at 50% occupancy.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** going from 25% to 50% occupancy on a latency-bound kernel
  is often 1.5–2×; going from 50% to 100% is usually <10%.

### G20 — Block and warp sizing
- **What:** block size should be a multiple of 32 threads (one warp),
  usually 128/256/512. 256 threads (8 warps) is the common default: enough
  warps per block for latency hiding, small enough to fit several blocks
  per SM. Sweep 128/256/512 per problem — the winner flips with the
  kernel's register and smem footprint. A block that is too large cannot
  co-reside with others; a block that is too small wastes the per-block
  overhead and the tail wave (G23).
- **Applies:** every kernel.
- **Does not apply:** fixed by the algorithm (e.g. one warp per row in a
  norm kernel — then the block size is the row count, not a free choice).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 10–30% from picking the right block size; the wrong size
  can halve performance through occupancy loss.

### G21 — `__launch_bounds__` and `maxnreg`: tell the compiler your budget
- **What:** `__launch_bounds__(BLOCK, MIN_BLOCKS)` caps registers per
  thread so the compiler spills *predictably* instead of silently
  over-allocating; the `maxnreg` kernel launch attribute caps registers
  per kernel at launch time. This is how you hold occupancy (G19) while
  keeping the compiler from over-allocating registers for a big unrolled
  loop. (→ T45)
- **Applies:** every kernel, once the tile/block shape is chosen.
- **Does not apply:** before the shape is chosen — a premature bound
  forces spills and hides the real register requirement.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** prevents silent occupancy collapse; typically 10–30% when
  the unconstrained compile would have used too many registers.

### G22 — Persistent kernels and work queues
- **What:** launch exactly #SMs CTAs; each CTA loops over a work queue
  (atomic counter) pulling tiles until none remain. Avoids per-tile launch
  and tail overhead, keeps pipeline state warm across tiles, and makes
  tile scheduling explicit (G60). (→ T31)
- **Applies:** GEMMs/convs with many tiles, especially small tiles where
  launch overhead matters; stream-K (G59) builds on this.
- **Does not apply:** kernels with few tiles (fewer than #SMs — the grid
  is already the persistent shape); kernels with cross-CTA synchronization
  per tile.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 5–20% from removing launch/tail overhead; required for
  stream-K and CLC-style scheduling.

### G23 — Wave quantization (tail effect)
- **What:** the GPU runs CTAs in waves of #SMs (× blocks-per-SM). If the
  tile count is 1.1 waves, the last wave runs at 10% utilization and the
  kernel takes 2 waves of time for 1.1 waves of work — a near-2× loss on
  the tail. Fixes: split-K (G58) or stream-K (G59) to fill the tail wave,
  smaller tiles so the wave count divides evenly, or persistent kernels
  (G22) with work stealing.
- **Applies:** every tiled kernel; worst when tile count is just over a
  whole number of waves.
- **Does not apply:** kernels whose grid is much larger than #SMs (the
  tail is a small fraction) or much smaller (single wave anyway).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (matters more on GB10: only
  48 SMs, so the wave is small and the tail is relatively larger).
- **Impact:** up to ~2× on awkward shapes; typically 5–15%.

### G24 — Grid-stride loops: one kernel, any size
- **What:** `for (i = blockIdx.x*blockDim.x + threadIdx.x; i < n;
  i += gridDim.x*blockDim.x)`. Decouples launch config from problem size:
  the same kernel handles 1,000 or 10,000,000 elements. Combine with
  float4 (G01) by striding in units of 4. (→ T41)
- **Applies:** elementwise, reductions, scans, any 1-D problem; the
  fallback path for irregular sizes in tiled kernels.
- **Does not apply:** tiled kernels where the tile grid *is* the problem
  decomposition (there, use a work queue, G22).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** correctness and generality, not speed — but a fixed grid of
  #SMs blocks with a grid-stride loop is the basis of persistent kernels.

### G25 — Register-pressure management
- **What:** the register file is 64K 32-bit registers per SM (256 KB).
  Live ranges that exceed it spill to local memory (or smem, G17).
  Manage pressure by: shrinking live ranges (recompute instead of
  holding, G07), splitting kernels, using `__launch_bounds__` (G21),
  and checking `nvcc --ptxas-options=-v` for registers/thread and spill
  counts after every structural change. Accumulators are the usual
  culprit — a 128×128 FP32 tile needs 64 accumulator registers per
  thread in a 256-thread block.
- **Applies:** every kernel with large tiles or deep unrolls.
- **Does not apply:** small kernels that fit comfortably — do not
  contort code to save registers it does not need.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (worst on sm_121: accumulators
  live in registers and there is no TMEM to offload them to).
- **Impact:** a spilling kernel is often 2–5× slower than the same kernel
  with registers that fit; fixing spills is usually the largest single win
  after tiling.

### G26 — Dynamic shared-memory sizing
- **What:** static smem is capped at 48 KB; larger allocations need
  dynamic smem (`extern __shared__`) plus `cudaFuncSetAttribute(...,
  cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` before launch.
  Check the return code — a failed attribute set silently leaves the
  kernel at the 48 KB default and the launch then fails or misbehaves.
  Maximums: 227 KB/block on sm_90/sm_100, 99 KB/block on sm_121.
- **Applies:** every tiled kernel using more than 48 KB of smem.
- **Does not apply:** kernels under 48 KB (static smem is simpler).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (limits differ — 99 KB cap
  is the binding GB10 constraint for tile sizes).
- **Impact:** correctness of large-tile launches; without it, large tiles
  cannot run at all.

---

# 4. Instruction-level optimization

Each SM issues a limited number of instructions per cycle (4 warp-schedulers,
1 instruction per scheduler per cycle on modern NVIDIA). Instruction count,
issue efficiency, and divergence are the ceiling once memory is handled.

### G27 — Instruction-level parallelism (ILP)
- **What:** give each thread several *independent* operations in flight so
  the warp scheduler can issue them while earlier ones wait on latency.
  A thread that does one load, waits, then one multiply stalls; a thread
  that issues 4 independent loads then 4 independent multiplies hides the
  load latency without needing more warps. ILP is the alternative to
  occupancy for latency hiding (G19) — use it when occupancy is capped by
  registers or smem.
- **Applies:** every loop body; especially important at low occupancy
  (large-tile GEMM, where few warps are resident).
- **Does not apply:** when the operations are genuinely dependent (a
  serial chain) — then restructure the algorithm (G62) instead.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 1.5–3× on latency-bound loops at low occupancy; the
  standard reason an unrolled loop beats a rolled one.

### G28 — Loop unrolling
- **What:** `#pragma unroll` (full, or by N) replicates the loop body so
  the compiler can schedule independent iterations together (G27) and
  eliminate loop overhead and index arithmetic. Full unroll of a
  compile-time-known small loop; partial unroll (e.g. by 4) of a long loop.
- **Applies:** inner loops with known trip counts (K-steps, unrolled
  epilogues, small fixed-size reductions).
- **Does not apply:** blindly — unrolling increases code size (icache
  pressure) and register pressure (G25). A loop unrolled 16× that spills
  is slower than the rolled version.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 10–50% on tight loops; negative when it causes spills or
  icache misses — always check `ptxas -v` after unrolling.

### G29 — Predication vs branching
- **What:** short conditional assignments compile to predicated
  instructions (both sides execute, result selected) rather than branches.
  Predication avoids branch overhead and divergence for short conditionals
  but executes both paths. Use `?:` and branchless selects for short
  conditionals; use real branches when one side is long or expensive.
  `__syncwarp()` with a uniform predicate is cheaper than a divergent
  branch that reconverges.
- **Applies:** boundary checks, min/max clamps, small conditional updates.
- **Does not apply:** long conditional blocks, early exits, or conditions
  that are warp-uniform (a uniform branch costs nothing — the compiler
  usually proves uniformity).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 5–20% on branchy kernels; predication of a long block is
  a pessimization, not an optimization.

### G30 — Warp shuffles: intra-warp exchange without smem
- **What:** `__shfl_down_sync(mask, val, offset)`,
  `__shfl_up_sync`, `__shfl_xor_sync` move a register value between
  lanes of a warp in ~1 cycle, with no smem and no `__syncthreads`.
  A full warp reduction is 5 shuffle steps (offsets 16,8,4,2,1).
  `__reduce_add_sync` (sm_80+) does an integer warp reduction in one
  instruction. (→ T37)
- **Applies:** reductions, dot products, norms, top-k partials, softmax
  rowmax/rowsum (G61), broadcast of a value from lane 0.
- **Does not apply:** exchange across warps (needs smem, G13); all 32 lanes
  must participate (converged) or the shuffle is undefined.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** a shuffle reduction is ~5× faster than the equivalent
  smem reduction (no smem traffic, no barrier); removes the barrier from
  the inner loop.

### G31 — Ballot, vote, and match
- **What:** `__ballot_sync(mask, pred)` returns a 32-bit mask of which
  lanes satisfy a predicate; `__any_sync`/`__all_sync` reduce a predicate
  across the warp; `__match_sync` groups lanes by value. These turn
  per-lane conditions into warp-wide decisions in one instruction — e.g.
  "does any lane need the slow path", "which lanes hold this key".
- **Applies:** early-exit checks, compaction predicates, duplicate
  detection, warp-level control flow.
- **Does not apply:** when the predicate is uniform (a plain `if` is
  cheaper); across warps.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** one instruction replaces a smem exchange + barrier;
  typically small in isolation, large when it removes a branch from a
  hot loop.

### G32 — Fast math: know the error budget
- **What:** `--use_fast_math` enables `__expf`, `__logf`, `__fdividef`,
  approximate `tanhf`, and flush-to-zero. Transcendentals run 2–10×
  faster. `__expf` error is ~1e-6 relative in normal ranges (worse at
  extremes); `__logf` is worse near 0; `__fdividef` is wrong by up to
  2 ulp. (→ T43)
- **Applies:** softmax/exp-heavy kernels (G61), GELU (tanh approx), any
  kernel where the spec tolerance (e.g. 1e-5) is comfortably above the
  fast-math error.
- **Does not apply:** reductions of a sum (error compounds); division by
  small numbers; any kernel where the tolerance is tighter than the
  approximation error — always benchmark accuracy against the reference
  before committing.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 2–10× on transcendental-heavy code; 0 on kernels that do
  not use transcendentals.

### G33 — Integer arithmetic discipline
- **What:** 64-bit integer division and modulo are tens of instructions
  (software-emulated); 32-bit division is also slow. Replace division by
  a constant with multiplication by a magic number, use shifts for
  powers of two, precompute reciprocals, and keep index arithmetic in
  32-bit (64-bit addressing is needed only for the final pointer
  computation). Use `__umulhi`/`__mulhi` for wide multiplies.
- **Applies:** index math in every kernel (tile coordinates, strides,
  flattening multi-dimensional indices).
- **Does not apply:** when the divisor is a runtime value that cannot be
  strength-reduced — then hoist the division out of the inner loop.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** a 64-bit divide in an inner loop can dominate the kernel;
  removing it is often 2–10× on index-heavy code.

### G34 — Packed math and DPX: two (or four) ops per instruction
- **What:** `half2`/`bf162` types pack two FP16/BF16 values into one
  32-bit register with single-instruction add/mul (`__hadd2`,
  `__hmul2`); `__dp4a` computes a 4-way INT8 dot product in one
  instruction; DPX instructions (sm_90+) accelerate packed integer ops
  (`__vimax3_s32`, `__vibmax_s32`, 16-bit multiplies). Use packed types
  for elementwise math on narrow data.
- **Applies:** FP16/BF16 elementwise chains; INT8 dot products (quantized
  inference, distance metrics); integer min/max heavy code (DPX).
- **Does not apply:** FP32 math (no packed FP32×2 in one instruction on
  the CUDA cores — that is what tensor cores are for, G36–G44).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (DPX requires sm_90+; all
  three qualify).
- **Impact:** 2× on packed elementwise math; `__dp4a` is 4× the INT8
  throughput of scalar ops.

### G35 — Divergence elimination
- **What:** when lanes of a warp take different branches, both paths
  execute serially (divergence). Eliminate it by restructuring: sort or
  group work so warps are uniform (e.g. process boundary tiles with a
  separate code path instead of a per-thread branch), hoist
  warp-uniform conditions out of the loop, or replace data-dependent
  branches with predication (G29) or shuffles (G30).
- **Applies:** kernels with data-dependent control flow (sparse data,
  variable-length rows, boundary handling).
- **Does not apply:** warp-uniform branches (free); short conditionals
  better handled by predication.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** a fully diverged branch costs 32× the uniform cost on that
  code; restructuring is often the largest win on irregular workloads.

---

# 5. Tensor cores

Tensor cores are the compute engine for matrix math: 989 TFLOPS FP16 on H100,
2,250 on B200 (dense). The three architectures have three different tensor
instructions — this is the most arch-sensitive category in the doc.

### G36 — `mma.sync`: warp-level tensor cores (the universal path)
- **What:** `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` — a warp
  of 32 threads cooperatively computes a 16×8×16 FP16 matrix multiply,
  fragments in registers, accumulator in registers. Variants exist for
  FP16, BF16, TF32 (`m16n8k8`), FP8 (`m16n8k32`), INT8/INT4, and FP4.
  Operands are loaded with `ldmatrix` (G16). This is the *only* tensor
  path on sm_121 and the fallback path everywhere else.
- **Applies:** every GEMM/attention/linear kernel where a warpgroup or
  tcgen05 path is unavailable or the tile is small.
- **Does not apply:** as the primary path on sm_90/sm_100, where WGMMA /
  tcgen05 give 2–4× the throughput of warp-level MMA.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (the only path on sm_121).
- **Impact:** the baseline tensor path; on sm_121 it is the whole tensor
  story, so tile shapes and `ldmatrix` efficiency decide GEMM speed.

### G37 — WGMMA: warpgroup MMA (Hopper)
- **What:** `wgmma.mma_async` issues a matrix multiply from one warpgroup
  (128 threads). Operands come from smem (SS mode) or registers+smem (RS
  mode); accumulators live in registers. Canonical shapes `m64nNk16`
  (FP16/BF16) and `m64nNk32` (FP8). Async: `wgmma.fence`,
  `wgmma.commit_group`, `wgmma.wait_group` bound in-flight groups.
  Requires `sm_90a`. (→ T01)
- **Applies:** every GEMM/attention/linear kernel on sm_90 — the single
  biggest jump in the classic progression (naive 0.38 → TMA+WGMMA 284
  TFLOPS on H800, per the Croqtile worklog).
- **Does not apply:** sm_100 (use tcgen05, G38) and sm_121 (no WGMMA
  hardware — will not compile or run).
- **Arch:** sm_90 ✓ · sm_100 ✗ · sm_121 ✗.
- **Impact:** 2–4× over `mma.sync` on the same problem; the difference
  between 40% and 90% of peak on Hopper GEMM.

### G38 — `tcgen05` + TMEM: Blackwell datacenter tensor cores
- **What:** `tcgen05.mma` is issued by **one thread** (not a warpgroup),
  reads operands directly from smem (no `ldmatrix`), and writes the
  accumulator to **Tensor Memory** (TMEM, 256 KB/SM) instead of registers.
  Max shapes: m128n256k16 (BF16, 1 CTA), m256n256k16 (2-CTA cooperative,
  G39). Requires `sm_100a`. The instruction descriptor (`idesc`) packs
  dtype/shape; operand descriptors describe smem layouts and swizzle.
  (→ T11, T12)
- **Applies:** every GEMM/attention/linear kernel on sm_100.
- **Does not apply:** sm_90 (WGMMA instead) and sm_121 (no tcgen05/TMEM).
- **Arch:** sm_90 ✗ · sm_100 ✓ · sm_121 ✗.
- **Impact:** removes the register pressure that capped Hopper tile
  sizes; the step that takes a Blackwell GEMM from ~80% to ~98% of cuBLAS
  in NVIDIA's tuning-guide progression.

### G39 — 2-SM cooperative MMA
- **What:** two SMs cooperate on a single MMA (`cta_group::2`), reaching
  m256n256k16 BF16 — double the 1-CTA width. The two CTAs form a 2-CTA
  cluster and share operand tiles; TMEM accumulators are per-SM and
  combined in the epilogue via DSMEM. (→ T13)
- **Applies:** large GEMMs where a 256-row tile beats 128-row on
  arithmetic intensity.
- **Does not apply:** small problems — the 2-CTA overhead loses to 1-CTA;
  sm_90/sm_121 (no tcgen05, no DSMEM on sm_121).
- **Arch:** sm_90 ✗ · sm_100 ✓ · sm_121 ✗.
- **Impact:** the tuning-guide step from ~80% to ~86% of cuBLAS on large
  GEMMs; negative on small ones — benchmark (G82).

### G40 — FP8 tensor cores (E4M3 / E5M2)
- **What:** tensor cores natively consume FP8: E4M3 (4 exponent, 3 mantissa
  bits, max ~448) and E5M2 (5 exponent, 2 mantissa, max ~57,344). Throughput
  is 2× FP16. Accumulation stays FP32. Per-tensor or per-block scales are
  applied in the epilogue (or with `wgmma` scale-D). Types:
  `__nv_fp8_e4m3`, `__nv_fp8_e5m2` in `cuda_fp8.h`. (→ T08)
- **Applies:** GEMM/attention/quantized matmul where the problem tolerates
  FP8 (FP8-input problems, quantized matmul, inference-style kernels).
- **Does not apply:** where the spec demands FP32 output accuracy — FP8
  has ~3 decimal digits; never silently substitute it for FP32 math.
- **Arch:** sm_90 ✓ (`m64nNk32`) · sm_100 ✓ · sm_121 ✓ (`m16n8k32`).
- **Impact:** 2× tensor throughput over FP16; the accuracy cost must be
  verified per problem, not assumed.

### G41 — FP4 / NVFP4 / MX block scaling
- **What:** sub-byte tensor math: FP4 (E2M1) at 2× FP8 throughput, with
  block scales (NVFP4: per-32-element FP8 scales; MXFP4/MXFP8: UE8M0
  microscaling). On sm_100, `tcgen05` has native FP4 variants with
  block-scale descriptors. On sm_121, `mma.kind::mxf4.block_scale` is
  available only under the family target `sm_121f`. (→ T16, T24)
- **Applies:** quantized matmul / MoE / inference-style problems where the
  spec allows 4-bit inputs.
- **Does not apply:** FP32-accuracy problems, ever; sm_90 has no FP4
  tensor path at all.
- **Arch:** sm_90 ✗ · sm_100 ✓ · sm_121 ◐ (`sm_121f` only, mxf4).
- **Impact:** 2× over FP8 (4× over FP16) on tensor throughput; block
  scales are per-32-element groups — wrong granularity is wrong results.

### G42 — TF32 and 3×TF32
- **What:** TF32 is a 19-bit float (10 mantissa bits) that tensor cores
  process at FP16-like rates (`mma.sync.m16n8k8.tf32`). Error is ~1e-3
  relative — it FAILS a 1e-5 accuracy check. 3×TF32 splits an FP32 value
  into a big TF32 part, a small TF32 part, and a residual, doing three
  TF32 MMAs to recover near-FP32 accuracy (~1e-7) at ~1/3 the TF32 rate.
- **Applies:** TF32 where the tolerance allows it; 3×TF32 as a
  near-FP32-accuracy path on tensor cores when FP32 CUDA cores are too
  slow and true FP32 MMA does not exist.
- **Does not apply:** TF32 for FP32-accuracy problems without verification;
  3×TF32 when plain FP32 (CUDA cores) is fast enough for the problem size.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** TF32 is ~2× the FP16 rate class on Hopper; 3×TF32 recovers
  FP32-level accuracy at roughly FP16 speed.

### G43 — 2:4 structured sparsity (sparse tensor cores)
- **What:** tensor cores accelerate 2:4 structured sparsity (2 non-zeros
  per 4 elements) at 2× the dense rate. The sparse matrix is stored
  compressed (values + 2-bit metadata per group of 4); the dense operand
  is selected by the metadata in hardware. Requires the sparsity pattern
  to be enforced (pruning with the 2:4 constraint).
- **Applies:** pruned inference weights, sparse GEMM where the sparsity
  pattern is guaranteed 2:4.
- **Does not apply:** unstructured sparsity (no hardware acceleration);
  dense problems; training (the pattern changes every step).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (via `mma.sync` sparse
  variants; verify on hardware).
- **Impact:** 2× tensor throughput on compliant sparse matrices; 0 if
  the pattern is not 2:4.

### G44 — Accumulator placement: registers vs TMEM
- **What:** on sm_90/sm_121 the MMA accumulator lives in registers,
  which caps tile size by register pressure (G25) — a 128×256 FP32
  accumulator needs 128 registers per thread in a 128-thread warpgroup
  slice. On sm_100 the accumulator lives in TMEM (G38), removing that
  cap and letting tiles grow. The epilogue reads the accumulator from
  wherever it lives: registers → vectorized store or `stmatrix`;
  TMEM → `tcgen05.ld` (preferably overlapped with the next tile's MMA,
  G68).
- **Applies:** every tensor kernel — the placement decision drives tile
  size, register budget, and epilogue design.
- **Does not apply:** n/a — every MMA has an accumulator somewhere; the
  choice is architectural, not optional.
- **Arch:** sm_90 ✓ (registers) · sm_100 ✓ (TMEM) · sm_121 ✓ (registers).
- **Impact:** TMEM is what lets Blackwell GEMMs use 256-row tiles;
  register accumulators cap sm_121 tiles and are the reason GB10 GEMMs
  stay small.

---

# 6. Async execution and data movement

The async family — TMA, mbarrier, warp specialization, clusters — is what
turns a fast MMA into a fast kernel. These are the mechanisms behind
pipelining (G14) and overlap.

### G45 — `cp.async`: the pre-TMA async copy
- **What:** `cp.async.cg.shared.global [dst], [src], 16;` copies 16 bytes
  global→smem without occupying a register, with `cp.async.commit_group` /
  `wait_group` for completion. `__pipeline_memcpy_async` or
  `cuda::memcpy_async` in C++. (→ T47)
- **Applies:** the sm_121 fallback when TMA is awkward (irregular shapes,
  gather patterns TMA cannot express), and any kernel where TMA's
  tensor-map setup costs more than it saves.
- **Does not apply:** as the primary loader on sm_90/sm_100 — TMA (G46)
  is strictly better there (one instruction per tile vs one per 16 bytes).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes register round-trips for staged loads; 10–30% over
  synchronous loads on tiled kernels. Still costs issue slots (one per
  16 bytes per thread) — unlike TMA.

### G46 — TMA: Tensor Memory Accelerator (one thread moves a tile)
- **What:** a hardware unit that copies a multi-dimensional tile
  global→shared (or shared→global for stores) from a single thread
  issuing one instruction. Host creates a tensor map once
  (`cuTensorMapEncodeTiled`); device issues
  `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes`.
  v2 on sm_100 adds multicast and improved async semantics. (→ T02, T14, T20)
- **Applies:** any kernel that stages tiles through smem (GEMM, attention,
  conv, stencil). Replaces per-thread address arithmetic + `cp.async`.
- **Does not apply:** gather/scatter, irregular shapes, or tiles smaller
  than the TMA setup cost (then G45 is cheaper).
- **Arch:** sm_90 ✓ (v1) · sm_100 ✓ (v2) · sm_121 ✓ (no multicast).
- **Impact:** frees all threads from load duty; the TMA+WGMMA GEMM
  progression (naive 0.38 → 284 TFLOPS on H800) is mostly TMA + pipeline.

### G47 — `mbarrier`: async completion object
- **What:** the completion primitive for TMA/WGMMA/tcgen05.
  `mbarrier.init`, `mbarrier.arrive.expect_tx` (producer declares the
  byte count), `mbarrier.try_wait.parity` (consumer waits on the phase
  bit). One barrier per pipeline stage; the phase bit flips each cycle.
  (→ T03)
- **Applies:** any TMA/WGMMA/tcgen05 kernel; any multi-stage pipeline.
- **Does not apply:** synchronous kernels (plain `__syncthreads` is
  simpler and cheaper when nothing is async).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** correctness of async pipelines; a phase-bit inversion bug
  deadlocks or reads stale data — the #1 pipeline bug class.

### G48 — Warp specialization: producers load, consumers compute
- **What:** split the CTA's warps into roles. One producer warp(group)
  issues TMA loads and manages the mbarrier pipeline; 1–3 consumer
  warpgroups run the MMA and never touch global memory. In CUTLASS's
  cooperative kernel: producer warpgroup 40 regs/thread, consumers 232.
  (→ T04)
- **Applies:** compute-bound GEMM/attention on sm_90/sm_100.
- **Does not apply:** on sm_121 the payoff is small (no WGMMA/tcgen05
  to feed); memory-bound kernels (the load path is the bottleneck, not
  the split).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (works, low payoff).
- **Impact:** ~5–15% over non-specialized at the same tile sizes on
  Hopper/Blackwell; essential once WGMMA is in place.

### G49 — `setmaxnreg`: per-warp register budgets
- **What:** `setmaxnreg.inc.sync.aligned.u32 N` / `.dec` lets a warp
  change its register allocation at runtime. Producers `.dec` to 32–56
  regs, consumers `.inc` to 232–256. (→ T05)
- **Applies:** any warp-specialized kernel (G48). Without it, all warps
  share one static budget and either producers waste registers or
  consumers spill.
- **Does not apply:** non-specialized kernels; sm_100 mostly (accumulators
  live in TMEM, so the consumer register budget matters less).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (documented for sm_90a/
  sm_100a; verify on sm_121 with `ptxas` before relying on it).
- **Impact:** the enabler for G48; without it warp specialization cannot
  hold its register split.

### G50 — Thread-block clusters and distributed shared memory (DSMEM)
- **What:** launch up to 16 CTAs as a cluster (`cudaLaunchKernelEx` +
  `cudaLaunchAttributeClusterDimension`, or `__cluster_dims__`). CTAs in
  a cluster read each other's smem via `mapa.shared::cluster` /
  `cluster.map_shared_rank` and synchronize with `barrier.cluster.arrive`
  / `cluster.sync()`. Portable cluster size is 8; B200 allows nonportable
  16 with `cudaFuncAttributeNonPortableClusterSizeAllowed`. (→ T06)
- **Applies:** GEMM/attention where one tile is reused by several CTAs
  (G51 multicast), cross-CTA reductions without global memory, 2-SM MMA
  (G39).
- **Does not apply:** sm_121 (1×1×1 only — a cluster launch with size > 1
  fails at launch); when the cluster occupies a whole GPC and hurts
  scheduling flexibility.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✗.
- **Impact:** DSMEM reads are slower than local smem — use for reuse, not
  hot data; the win is the multicast/reuse it enables, not DSMEM itself.

### G51 — TMA multicast: one load feeds many CTAs
- **What:** a single TMA load delivers the same tile to the smem of every
  CTA in a cluster (`...multicast::cluster`, mask selects destination
  CTAs). In FlashAttention-3, K and V tiles are multicast to all CTAs in
  the cluster. (→ T07, T14)
- **Applies:** attention (K/V shared across query blocks), GEMM with
  cluster reuse of A or B tiles, conv with shared weights.
- **Does not apply:** sm_121 (no multicast — each CTA loads its own
  tiles); when CTAs in the cluster need different tiles.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✗.
- **Impact:** divides the global traffic for a shared tile by the cluster
  size; in attention it is the difference between loading K/V once per
  query block and once per cluster.

### G52 — PDL: programmatic dependent launch (overlap kernels)
- **What:** `cudaLaunchAttributeProgrammaticStreamSerialization` on the
  launch; inside the kernel, `cudaTriggerProgrammaticLaunchCompletion()`
  signals the next kernel may start, and `cudaGridDependencySynchronize()`
  waits for the previous kernel's completion point. Overlaps the *tail* of
  kernel N with the *head* of kernel N+1 (e.g. weight prefetch while the
  producer kernel still runs). (→ T17)
- **Applies:** multi-kernel pipelines (fused sequences, decode steps,
  GEMM-then-epilogue chains) where launch gaps are measurable.
- **Does not apply:** when the next kernel's early work depends on the
  previous kernel's late work — a misplaced
  `cudaGridDependencySynchronize` serializes everything and is worse
  than no PDL.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** typically a few percent on multi-kernel pipelines; larger
  when kernels are short and launch-bound.

### G53 — `elect.sync`: one thread issues, the rest wait
- **What:** `elect.sync` picks one thread (usually lane 0) to issue
  TMA/tcgen05/`setmaxnreg` while the rest of the warp proceeds. PTX:
  `elect.sync _ , %pred;` or CUTLASS `cutlass::arch::elect_one_warp()`.
  (→ T49)
- **Applies:** every TMA issue (G46), every tcgen05 issue (G38), any
  single-thread operation in a warp-specialized kernel (G48).
- **Does not apply:** operations every thread must perform.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** correctness of single-issuer patterns; the electing
  predicate must be uniform across the warp or the warp diverges.

### G54 — `fence.proxy.async`: async-proxy visibility
- **What:** TMA and WGMMA/tcgen05 access smem through the *async proxy*,
  while normal threads use the *generic proxy*.
  `fence.proxy.async.shared::cta` makes generic-proxy writes visible to
  the async proxy and vice versa. (→ T48)
- **Applies:** after writing a tensor map or smem data that TMA/WGMMA
  will read; after `tcgen05` writes TMEM that generic-proxy code reads.
- **Does not apply:** kernels with no async-proxy operations.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** correctness — a missing fence is the classic
  silent-corruption bug (data looks right in a debugger, wrong at speed).

### G55 — Cluster Launch Control (CLC): hardware tile scheduling
- **What:** hardware-level dynamic tile scheduling for persistent kernels.
  Instead of a software atomic work queue (G22), CLC lets the hardware
  assign the next tile to the next free CTA in the cluster. Exposed
  through CUTLASS 4.x persistent kernels. The tuning guide's final step:
  persistent kernel + CLC reaches 98% of cuBLAS. (→ T15)
- **Applies:** persistent GEMM/conv kernels on sm_100 where tile count
  >> CTA count and tail effects matter.
- **Does not apply:** sm_90/sm_121 (sm_100 only); small tile counts.
- **Arch:** sm_90 ✗ · sm_100 ✓ · sm_121 ✗.
- **Impact:** lower scheduling overhead than a software work queue;
  the last few percent of the tuning-guide progression (86% → 98%).

### G56 — `cp.async.bulk`: 1-D bulk copy (non-tensor TMA)
- **What:** `cp.async.bulk.shared::cta.global` copies a contiguous 1-D
  range global→smem asynchronously, without a tensor map — TMA's
  bulk engine for flat data. `cp.async.bulk.commit_group` /
  `wait_group` for completion, or an mbarrier for the tensor form.
- **Applies:** flat staging (vectors, rows, partial tiles) where a tensor
  map is overkill; bulk stores (`cp.async.bulk.global.shared::cta`).
- **Does not apply:** multi-dimensional tiles (use tensor TMA, G46);
  tiny copies (per-thread loads are cheaper).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** same class as G46 for 1-D data; the cheapest way to move a
  large flat buffer into smem.

---

# 7. Algorithm-level techniques

The largest wins are algorithmic: a better algorithm beats a better-tuned
implementation of a worse algorithm. These are arch-independent in concept
and arch-sensitive only in their implementation (which MMA, which loader).

### G57 — Operator fusion
- **What:** fuse the producer and consumer (GEMM + bias + activation,
  norm + matmul, attention scores + softmax + PV) into a single kernel so
  intermediates never touch global memory. Keep the intermediate in
  smem/registers between the fused stages; use the epilogue (G68) for the
  pointwise tail. (→ T34)
- **Applies:** almost every problem that is a chain of ops (RMSNorm+linear,
  attention, MLP blocks, layernorm+GELU). The highest-value general trick
  on the bandwidth-starved GB10.
- **Does not apply:** when fusion increases register/smem pressure past
  spilling — a fused kernel that spills is slower than two unfused
  kernels. Fuse only while the intermediate fits on-chip.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes full read+write passes over intermediates; often
  1.5–2× on chained ops; on GB10 it is usually the single largest win.

### G58 — Split-K: parallelize a skinny K
- **What:** split the K dimension across G CTAs, each computing a partial
  sum, then reduce the G partials (second kernel, atomics, or a fixup
  pass). Trades extra output traffic for parallelism. (→ T32)
- **Applies:** skinny GEMMs (small M/N, large K), reductions with large K,
  any problem where the natural grid is too small to fill the GPU (GB10
  has only 48 SMs — split-K matters *more* here).
- **Does not apply:** when the grid already fills the GPU; when G is
  large and the reduction pass costs more than the split saves.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** fills the machine on skinny problems; up to 2× where the
  natural grid is a fraction of a wave (G23).

### G59 — Stream-K: split-K without the fixup kernel
- **What:** decompose work into fixed-size K-chunks and assign them to
  CTAs so every CTA gets equal work, even when the tile grid does not
  divide evenly. The CTA that finishes a tile's last chunk owns the
  epilogue; earlier chunks write partials to workspace. (→ T33)
- **Applies:** GEMMs with awkward shapes (odd M/N/K), grouped GEMM, conv
  stream-K.
- **Does not apply:** regular shapes where the tile grid already divides
  evenly — plain persistent kernels (G22) are simpler and as fast.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes the tail effect (G23) on irregular shapes; the
  standard fix when split-K's fixup kernel is the bottleneck.

### G60 — Tile scheduling / rasterization: L2 swizzle
- **What:** order the CTA tile grid so CTAs running concurrently share
  data in L2 — e.g. group tiles in 8-wide strips along M so neighbouring
  CTAs reuse the same B tiles (CUTLASS `RasterAlongN`, swizzled tile
  schedulers). Group size is tuned to L2 capacity (50 MB H100, 126 MB
  B200, 24 MB GB10 — group size must be much smaller on GB10). (→ T46)
- **Applies:** GEMM/conv where the working set exceeds L2 (almost always,
  except tiny problems).
- **Does not apply:** tiny problems that fit in L2 anyway; with persistent
  kernels the mapping must be applied to the *work queue order*, not the
  block index.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** 10–30% on large GEMMs from L2 hits that would otherwise
  be DRAM reads.

### G61 — Online softmax / FlashAttention: never materialize N×N
- **What:** process K/V in blocks, keep a running max `m` and running
  sum `l`, rescale the accumulator (`acc *= exp(m_old − m_new)`) per
  block. Memory O(N·d), not O(N²). Numerically stable by construction.
  The causal mask is applied to S before the rowmax, not after. (→ T36)
- **Applies:** attention, softmax-attention, grouped-query attention,
  any softmax over a long axis.
- **Does not apply:** short sequences where materializing the scores is
  cheaper than the rescale overhead (measure the crossover, usually N
  in the low hundreds).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** makes long-sequence attention possible at all (memory);
  2–4× over materializing implementations at moderate N.

### G62 — Decoupled look-back scan: single-pass prefix sum
- **What:** each block computes its local scan, publishes its aggregate
  with a state flag (invalid/partial/ready) via atomics, and later blocks
  "look back" and add preceding aggregates. One pass, no second kernel.
  (CUB's `DeviceScan` uses this.) (→ T38)
- **Applies:** prefix sums, segmented scans, stream compaction, radix
  sort passes.
- **Does not apply:** tiny scans (a single block + shuffle is faster);
  scans where a two-pass kernel is acceptable and simpler.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes a full extra pass over the data; the standard
  reason a scan runs at memory speed instead of half of it.

### G63 — Mixed-precision strategy
- **What:** choose the narrowest dtype the tolerance allows *per stage*:
  inputs in FP16/BF16/FP8, accumulation always FP32, epilogue in FP32
  with a final cast. BF16 has FP32's range (8 exponent bits) and is the
  safe default; FP16 has more mantissa but narrow range; TF32 has 10
  mantissa bits (~1e-3 error). Verify error empirically against the
  reference — never assume. (→ T39)
- **Applies:** GEMM, attention, conv, quantized matmul.
- **Does not apply:** where the spec demands FP32 end-to-end (inputs
  FP32, tolerance 1e-5) — then the math must be FP32 or TF32-with-FP32-
  accumulate at worst, and TF32 usually fails the check.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (available dtypes differ:
  FP4 only sm_100/sm_121f, G41).
- **Impact:** 2× tensor throughput per dtype step down (FP16→FP8→FP4);
  2–4× less memory traffic for the same data.

### G64 — In-kernel quantization and dequantization
- **What:** keep weights in INT4/INT8/FP8 in memory and dequantize in
  registers/smem on load (scales in registers, lookup or multiply), or
  feed quantized values directly to the tensor cores (G40/G41) so the
  dequantization happens *in* the MMA. Never dequantize in a separate
  pass — that pass costs the bandwidth the quantization was meant to save.
- **Applies:** quantized matmul, MoE, KV-cache attention with quantized
  K/V, any inference-style kernel with stored-low-precision weights.
- **Does not apply:** where weights are already FP16/BF16 (nothing to
  dequantize); where the scale granularity is wrong (per-32-element
  blocks for NVFP4 — wrong granularity is wrong results).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (tensor-core dequant only
  where the dtype exists, G40/G41).
- **Impact:** 2–4× less weight traffic; the dequantization itself is
  nearly free when fused into the load path.

### G65 — Sparsity (algorithmic)
- **What:** skip zeros structurally: 2:4 structured sparsity (G43),
  block sparsity (skip whole tiles), or dynamic sparsity (skip
  computation where the mask says zero). The win is proportional to the
  fraction skipped *and* to whether the skipping itself is cheap — a
  per-element branch that diverges (G35) can cost more than it saves.
- **Applies:** pruned weights, sparse attention patterns (sliding window,
  block-sparse), MoE routing (most experts inactive per token).
- **Does not apply:** dense problems; sparsity below ~50% (the bookkeeping
  exceeds the savings); unstructured sparsity on tensor cores (no
  hardware support — use CUDA cores or restructure).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** up to 2× (2:4 tensor cores) or proportional to the skipped
  fraction for block sparsity; negative for unstructured low sparsity.

### G66 — Recompute vs store (algorithmic)
- **What:** the algorithm-level form of G07: choose per intermediate
  whether to store it (paying memory) or recompute it (paying compute).
  Activation checkpointing in training is the canonical case; in kernels,
  recomputing attention scores per block (G61) instead of storing them is
  the same trade. Decide by arithmetic intensity (G78): if the recompute
  is cheap relative to the bytes, recompute.
- **Applies:** any multi-stage computation with large intermediates.
- **Does not apply:** when the recompute is expensive (transcendentals,
  divisions) or the intermediate is small.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes whole memory passes; the difference between O(N²)
  memory and O(N) in attention.

### G67 — Algorithm choice: Winograd, FFT, im2col
- **What:** pick the algorithm with the best arithmetic for the shape:
  Winograd (fewer multiplies for 3×3 conv, at the cost of numeric
  error and transform overhead), FFT-based convolution (O(N log N) for
  large kernels), im2col+GEMM (turns conv into a GEMM — best for 1×1
  and large-channel conv), direct conv with smem halos (best for small
  kernels and small channels).
- **Applies:** convolution, FFT, and any problem with multiple known
  algorithms (sorting: radix vs merge; top-K: radix-select vs sort).
- **Does not apply:** when the problem size is small enough that the
  transform overhead dominates — direct is usually best there.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** Winograd is ~2.25× fewer multiplies for 3×3 conv;
  FFT wins for kernels larger than ~7×7; im2col wins when the GEMM
  it produces is efficient.

### G68 — Epilogue design: the store path is part of the kernel
- **What:** do the pointwise tail (scale, bias add, GELU/SiLU/ReLU, cast
  to output dtype) while the accumulator is still in registers/TMEM, with
  vectorized stores. `stmatrix` to smem then TMA store (G46), or direct
  vectorized global stores. On sm_100, drain TMEM in slices interleaved
  with MMA issues so the epilogue overlaps the next tile ("overlapping
  accumulator"). (→ T10, T18, T35)
- **Applies:** every GEMM/attention/linear kernel.
- **Does not apply:** n/a — every kernel has an epilogue; the question is
  only whether it is fused (fast) or a separate pass (slow).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** a separate epilogue pass costs a full extra read+write of
  the output — the most common beginner loss; fusing it is typically
  10–30% of kernel time.

### G69 — Grouped and batched decomposition
- **What:** for grouped GEMM / batched matmul / grouped conv, schedule
  groups as separate tiles in one kernel rather than launching per group.
  The scheduler must handle uneven group sizes (small groups starve the
  grid — use stream-K, G59, across groups, or sort groups by size). For
  MoE, the routing (which tokens go to which expert) is index math; the
  GEMM is the cost — keep the routing cheap and the GEMMs batched.
- **Applies:** grouped GEMM, batched matmul, grouped conv, MoE dispatch.
- **Does not apply:** single-group problems (plain GEMM scheduling is
  simpler).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** one launch instead of G launches; removes launch overhead
  and lets small groups share the machine.

---

# 8. Launch and host-side techniques

A kernel that runs in 5 µs but takes 10 µs to launch is a launch-bound
problem, not a kernel problem. These techniques matter most for small,
frequent kernels.

### G70 — Streams and concurrency
- **What:** run independent kernels on different CUDA streams so they
  overlap on the GPU. Stream priorities (`cudaStreamCreateWithPriority`)
  let latency-sensitive work preempt bulk work. Events
  (`cudaEventRecord`/`cudaStreamWaitEvent`) express dependencies without
  synchronizing the host.
- **Applies:** multi-kernel pipelines with independent branches;
  overlapping H2D, compute, and D2H.
- **Does not apply:** a single serial dependency chain (nothing to
  overlap); when kernels are large enough to saturate the GPU alone.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** up to 2× on multi-kernel workloads with independent work;
  0 on a single stream-bound chain.

### G71 — CUDA Graphs: amortize launch overhead
- **What:** capture a sequence of kernel launches and copies into a graph
  (`cudaStreamBeginCapture` / `cudaGraphLaunch`) and replay it with one
  launch. Removes per-kernel CPU launch overhead (~3–10 µs per launch)
  and lets the GPU schedule back-to-back without host round-trips.
- **Applies:** repeated fixed-shape workloads (inference steps, training
  iterations, benchmark loops) where the launch sequence is identical
  every time.
- **Does not apply:** dynamic shapes or data-dependent launch sequences
  (graphs are static — use `cudaGraphExecKernelNodeSetParams` to update
  parameters, or fall back to streams).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** removes ~5–10 µs of CPU overhead per launch; for small
  kernels this can be larger than the kernel time itself.

### G72 — Launch-overhead reduction
- **What:** the cheapest launch is the one you do not do: fuse kernels
  (G57), use persistent kernels (G22) instead of many launches, keep
  launch configs small, and avoid `cudaDeviceSynchronize` in hot paths.
  A kernel launch costs ~3–10 µs of CPU time; a kernel that runs 5 µs
  is launch-bound at 2 launches per 10 µs.
- **Applies:** small kernels, many-kernel pipelines, real-time loops.
- **Does not apply:** large kernels where launch time is negligible
  relative to runtime.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** for a 5 µs kernel, halving launches is a 2× end-to-end win.

### G73 — Pinned memory and async H2D/D2H
- **What:** `cudaHostAlloc` / `cudaMallocHost` pinned buffers +
  `cudaMemcpyAsync` on a stream overlap copies with compute. On GB10
  (unified memory) there is no PCIe copy, but pinned+async still avoids
  page-fault stalls on first touch. (→ T42)
- **Applies:** any kernel with host-side input/output; end-to-end runs
  (the LeetGPU harness mostly measures kernel time, so this matters for
  end-to-end runs, not the kernel benchmark).
- **Does not apply:** device-only data; pageable memory with
  `cudaMemcpyAsync` on the default stream (synchronous).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (unified memory — no PCIe
  copy to hide; still avoids page faults).
- **Impact:** hides transfer time behind compute; pinned memory is a
  scarce host resource — do not pin gigabytes.

### G74 — Unified-memory hints: `cudaMemAdvise`, prefetch
- **What:** `cudaMemAdvise` (read-mostly, preferred location, accessed-by)
  and `cudaMemPrefetchAsync` guide page migration for managed memory.
  Read-mostly data can be replicated to every GPU that reads it; prefetch
  moves pages before first touch instead of faulting on it.
- **Applies:** multi-GPU managed-memory workloads; large managed
  allocations with predictable access patterns.
- **Does not apply:** on GB10, where unified memory is the native memory
  and there is nothing to migrate to; explicit `cudaMalloc` device memory
  (no pages to advise).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ◐ (native unified memory).
- **Impact:** removes page-fault stalls (each fault is ~10s of µs);
  read-mostly replication removes cross-GPU traffic.

### G75 — Multi-GPU: NCCL, NVLink, P2P
- **What:** scale beyond one GPU with NCCL collectives (all-reduce,
  all-gather, reduce-scatter), NVLink / NVSwitch interconnects, and
  peer-to-peer access (`cudaDeviceEnablePeerAccess`). NVLink-C2C on GB10
  links the CPU and GPU dies at ~900 GB/s coherent; inter-GPU NVLink is
  1.8 TB/s bidirectional on Blackwell (NVLink 5).
- **Applies:** tensor/pipeline parallelism, data-parallel training,
  multi-GPU inference.
- **Does not apply:** single-GPU problems; when the interconnect is
  slower than recomputing (G07).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** near-linear scaling when the communication is overlapped
  with compute; a non-overlapped all-reduce is pure overhead.

### G76 — Launch attributes: cluster dims, PDL, maxnreg
- **What:** per-launch attributes set with `cudaLaunchKernelEx`:
  cluster dimensions (G50), programmatic stream serialization for PDL
  (G52), `maxnreg` per launch, and `cudaFuncAttributeNonPortableClusterSizeAllowed`
  for 16-CTA clusters on B200. Setting them per launch (rather than
  per function) lets one kernel run in different modes.
- **Applies:** any kernel using clusters, PDL, or per-launch register caps.
- **Does not apply:** plain kernels — the defaults are fine.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ (cluster attribute is
  meaningless beyond 1×1×1 on sm_121).
- **Impact:** correctness of cluster/PDL launches; a missing attribute
  fails the launch or silently disables the feature.

### G77 — Avoiding device synchronization
- **What:** `cudaDeviceSynchronize` and `cudaStreamSynchronize` in hot
  paths stall the CPU and drain the GPU pipeline. Replace with events
  (`cudaEventQuery` for polling), stream-ordered dependencies, and async
  error checking (`cudaGetLastError` after the launch, not after a sync).
  Check errors asynchronously and only synchronize at real boundaries
  (end of a benchmark iteration, before reading results back).
- **Applies:** every host loop that launches kernels.
- **Does not apply:** at true synchronization points (reading results
  back to the host, before timing).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** a stray sync per iteration can halve throughput on
  short-kernel workloads; removing it is often the largest host-side win.

---

# 9. Profiling-guided optimization

Never optimize from intuition. The profiler tells you which category to work
in; the techniques above are the tools for the category it names.

### G78 — Roofline model: find the binding constraint first
- **What:** plot each kernel as (arithmetic intensity = FLOPs/byte,
  achieved FLOPS) against the machine's roofs (peak FLOPS, peak
  bandwidth). Below the ridge point the kernel is memory-bound (work
  categories 1–2); above it, compute-bound (categories 4–5). The ridge
  point is peak-FLOPS ÷ peak-bandwidth: H100 ~295 FLOP/B (FP16 tensor;
  ~20 FLOP/B for FP32 CUDA cores), B200 ~290 FLOP/B (FP16; ~10 FP32),
  GB10 ~0.5–1 FLOP/B (FP16, derived from the published 1 PFLOP FP4 sparse
  figure ⇒ ~125–250 TFLOPS FP16 dense against 273 GB/s) — GB10 is
  memory-bound for almost everything, which is why fusion (G57) and narrow
  storage (G06) matter most there.
- **Applies:** before any optimization, and after each round of changes
  (the binding constraint moves).
- **Does not apply:** n/a — skipping the roofline is how you spend a day
  optimizing the wrong bottleneck.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** prevents wasted work; the single highest-value step in
  this doc.

### G79 — Nsight Compute metrics: what each number diagnoses
- **What:** the metrics that name the bottleneck (run `ncu --set full`):
  - `sm__throughput.avg.pct_of_peak_sustained_elapsed` — overall SM
    utilization; low means the SMs are idle (launch-bound, tail effect,
    or sync stalls).
  - `dram__throughput.avg.pct_of_peak_sustained_elapsed` — DRAM
    utilization; near 100% with low SM throughput = memory-bound (work
    categories 1–2).
  - `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` —
    tensor-pipe utilization; low on a GEMM means the MMA is starved
    (pipeline or tile problem, categories 5–6).
  - `sm__warps_active.avg.pct_of_peak_sustained_active` — achieved
    occupancy (G19); low with high latency means too few warps.
  - `smsp__issue_active.avg.pct_of_peak_sustained_active` — issue
    utilization; low means the warp schedulers have nothing to issue
    (dependency stalls — work G27/G28 — or divergence, G35).
  - `lts__throughput.avg.pct_of_peak_sustained_elapsed` — L2
    throughput; high with low DRAM means good reuse (G60 working).
  - `l1tex__throughput.avg.pct_of_peak_sustained_elapsed` — L1/tex
    throughput; high with bank conflicts (G13) shows up here and in
    `l1tex__data_bank_conflicts`.
  - `launch__registers_per_thread`, `launch__shared_mem_per_block` —
    the resource footprint that decides occupancy (G19/G25/G26).
  - `smsp__sass_thread_inst_executed_op_hmma_pred_on.sum` — executed
    HMMA/MMA instructions (confirms the tensor path actually ran, G80).
- **Applies:** after every variant, before committing.
- **Does not apply:** n/a.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** the difference between optimizing the real bottleneck and
  a guessed one; typically saves an entire wasted iteration per round.

### G80 — SASS inspection: prove the instruction landed
- **What:** `cuobjdump --dump-sass` on the compiled kernel and grep for
  the instruction the trick should have produced (`wgmma`, `tcgen05`,
  `mma.sync`, `cp.async.bulk`, `LDG`, `RED`, `IMMA`). SASS shows what
  the compiler emitted, not what the hardware did — a `wgmma` in SASS
  that never issues (wrong predicate) looks fast in the dump and slow on
  the box. Always pair SASS with a timed run. (→ T50)
- **Applies:** after every variant, before committing.
- **Does not apply:** n/a.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** catches the "trick that did not land" — the compiler
  silently scalarizing a vectorized load, or a guard compiling out the
  fast path — before it wastes a benchmark cycle.

### G81 — Nsight Systems: host-side and launch gaps
- **What:** `nsys profile` shows the timeline: kernel launches, gaps
  between kernels, H2D/D2H copies, and CPU time. If the GPU timeline
  has gaps, the problem is host-side (G70–G77), not the kernel. If the
  kernels are back-to-back and slow, the problem is in the kernel
  (categories 1–7).
- **Applies:** whenever end-to-end time matters; whenever the kernel is
  fast in isolation but the pipeline is slow.
- **Does not apply:** single-kernel microbenchmarks (nothing to see on
  the timeline).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** distinguishes "kernel is slow" from "launches are slow" —
  two different fixes.

### G82 — Benchmarking discipline
- **What:** warm up (clocks ramp, caches fill), lock clocks where
  possible, run enough iterations for stable timing, report median (not
  mean) with variance, and always state the machine, the dtype, and the
  problem size. Compare against the roofline (G78), not against another
  kernel's number on a different GPU. A number without the machine is
  meaningless — a kernel that is 90% of cuBLAS on GB10 may be 40% on B200.
- **Applies:** every measurement, every transcript entry.
- **Does not apply:** n/a.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** prevents optimizing against noise and prevents
  cross-machine comparisons that mislead tuning (tile sizes tuned for
  GB10's 273 GB/s do not transfer to B200).

### G83 — Occupancy calculator and analysis
- **What:** the CUDA Occupancy Calculator (spreadsheet or
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` API, and the Occupancy
  section in Nsight Compute) computes the limiting resource — registers,
  smem, or threads — for a given block size. Use it to find *which*
  resource caps occupancy before changing the kernel to fix it.
- **Applies:** when occupancy (G19) is low and the cause is unknown.
- **Does not apply:** when the kernel is intentionally low-occupancy
  (large-tile GEMM) — the calculator reports the fact, not a problem.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓.
- **Impact:** turns "occupancy is low" into "registers cap it at 3
  blocks/SM" — a fixable statement.

---

# How to choose: the order to apply techniques

Optimize a kernel from scratch in this order. Do not skip ahead — each
step changes what the next step can do.

1. **Roofline first (G78).** Measure the baseline, compute arithmetic
   intensity, find the binding constraint. If you cannot state the
   bottleneck, you are guessing.
2. **Correctness baseline.** Naive kernel, verified against the reference,
   benchmarked. Every later variant is compared against this number.
3. **Memory: coalescing + vectorized I/O (G02, G01).** The cheapest wins
   in the doc. Fix layout (G09) and alignment/tails (G08) at the same time.
4. **Reuse: smem tiling + fusion (G11, G57).** Stage tiles, fuse the chain
   so intermediates stay on-chip. This is where most of the win lives on
   bandwidth-bound hardware.
5. **Pipeline the loads (G14, G45/G46, G47).** Double-buffer, then
   multi-stage; TMA where it applies. The kernel should never stall
   waiting for data it could have loaded earlier.
6. **Occupancy and latency hiding (G19–G22, G27–G28).** Enough warps, or
   enough ILP, to cover the remaining latency. Set `__launch_bounds__`
   (G21) once the shape is fixed.
7. **Tensor cores (G36–G44).** Pick the MMA for the arch (WGMMA sm_90,
   tcgen05 sm_100, `mma.sync` sm_121), get the operand path right
   (TMA → smem → MMA), and verify in SASS (G80).
8. **Advanced overlap (G48–G52, G55).** Warp specialization, clusters +
   multicast, PDL, CLC — only after the basic pipeline works. These are
   the last 10–20%, and the easiest to get wrong.
9. **Tile scheduling and shape fixes (G58–G60, G23).** Split-K / stream-K
   for skinny shapes, rasterization for L2, persistent kernels for
   launch overhead. Apply when the profile shows a tail or L2 problem.
10. **Numerics (G32, G42, G63–G64).** Fast math, TF32, narrower dtypes —
    only inside the error budget, verified against the reference after
    every change.
11. **Host-side (G70–G77).** Streams, graphs, launch overhead — only when
    `nsys` (G81) shows gaps between kernels.
12. **Verify with the profiler (G79–G80) and repeat.** Each round moves
    the bottleneck; re-run the roofline and go back to step 3 for the
    new constraint. Stop when the kernel is at the roofline or when the
    next technique's measured gain is within noise.

**Per-architecture notes for the checklist:** on GB10, steps 3–4 matter
most (273 GB/s, 128 KB smem, 99 KB/block) and step 7 is `mma.sync` only;
on B200, steps 7–8 matter most (TMEM, tcgen05, CLC) and step 4 is
constrained by the 228 KB smem; on H100, step 7 is WGMMA and step 8 is
clusters + multicast. Never tune tile sizes on one arch and assume they
transfer to another.

---

# Sources

- NVIDIA CUDA C++ Programming Guide (compute capabilities, occupancy,
  shared memory limits) — https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA Blackwell Tuning Guide 12.8 (sm_100 vs sm_120: 64 vs 48 warps/SM,
  228 KB vs 128 KB smem, 227 KB vs 99 KB/block, cluster size 8 portable /
  16 nonportable) —
  https://docs.nvidia.com/cuda/archive/12.8.1/blackwell-tuning-guide/index.html
- NVIDIA Hopper Tuning Guide (WGMMA, TMA, clusters) —
  https://docs.nvidia.com/cuda/hopper-tuning-guide/
- NVIDIA Blackwell Architecture whitepaper (B200: 148 SMs, 592 tensor
  cores, 256 KB TMEM/SM, 126 MB L2 in two partitions, 180 GB usable at
  7.7 TB/s HGX / 192 GB physical) — https://www.nvidia.com/en-us/data-center/resources/blackwell-architecture/
- NVIDIA DGX Spark specifications (GB10: 48 SMs, 6,144 CUDA cores, 192
  tensor cores, 273 GB/s, 128 GB LPDDR5X) —
  https://www.nvidia.com/en-us/products/workstations/dgx-spark/
- NVIDIA GB10 Hot Chips 2025 presentation (48 SMs, 5th-gen tensor cores,
  1 PFLOP FP4 sparse, 16 MB system-level cache, 31 TFLOPS FP32) —
  https://hc2025.hotchips.org/assets/program/conference/day2/21_nvidia_skende_final.pdf
- NVIDIA PTX ISA 8.x (wgmma, tcgen05, mbarrier, setmaxnreg, elect.sync,
  fence.proxy.async, TMA descriptors) —
  https://docs.nvidia.com/cuda/parallel-thread-execution/
- CUTLASS documentation and Blackwell GEMM examples (warp specialization,
  ping-pong vs cooperative, TMA multicast, CLC, overlapping accumulator) —
  https://github.com/NVIDIA/cutlass
- CUTLASS 4.3.4 changelog (PDL support, sm_100 persistent GEMM, conv
  stream-K) — https://docs.nvidia.com/cutlass/4.3.4/CHANGELOG.html
- cuBLASDx supermma API (consumer Blackwell = `mma.sync` only) —
  https://docs.nvidia.com/cuda/cublasdx/performance_guide_api_supermma.html
- NVIDIA Nsight Compute documentation (metric names, profiling workflow) —
  https://docs.nvidia.com/nsight-compute/
- NVIDIA Nsight Systems documentation —
  https://docs.nvidia.com/nsight-systems/
- FlashAttention-3 (TMA multicast, warp specialization, FP8) —
  https://arxiv.org/abs/2407.08608
- Croqtile Hopper GEMM worklog (naive 0.38 → TMA+WGMMA 284 TFLOPS) —
  https://github.com/lancerlab/croqtile-tutorial/blob/HEAD/optimization/dense-gemm-fp16-from-naive.md
- backend.ai, "Is DGX Spark Actually Blackwell?" (sm_100 vs sm_12x table) —
  https://www.backend.ai/blog/engineering/2026-02-is-dgx-spark-actually-a-blackwell
- robertz.co, "Blackwell four ways: RTX 5090, DGX Spark GB10, B200, B300" —
  https://robertz.co/feeds/hardware/blackwell-rtx-5090-gb10-b200-b300/
- TechPowerUp GPU database (B200: 148 SMs, 18,944 cores, 592 tensor cores,
  50 MB L2 per-die figure — see note in text; H100/B200 specs) —
  https://www.techpowerup.com/gpu-specs/b200-sxm-192-gb.c4210
- GB10 architecture explorer (48 SMs, 192 tensor cores, 24 MB GPU L2,
  32 MB CPU L3) — https://arch.hw.gaema.ai/nvidia/dgx-spark/
- Companion doc: `OPTIMIZATION_TRICKS.md` in this directory (T01–T50,
  LeetGPU-specific application of these techniques, with per-problem
  applicability matrix).
