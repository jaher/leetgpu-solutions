# GPU Kernel Optimization Techniques — Beyond T01–T52
## Official-docs sweep + prior web sweep (2026-12-01)

## Summary
**Answer first:** 30+ genuinely new, actionable techniques were found, all with a concrete instruction/intrinsic/directive and a minimal usage sketch below. They are grouped by arch. Highest-value, measurable ones for the 147 LeetGPU kernels:

1. **`redux.sync` / `__reduce_*_sync`** — 1-instruction warp reduction, **4.74×** vs shuffle butterfly in isolation (A10G, sm_86); f32 form only sm_100a/sm_100f. Reductions/scans.
2. **256-bit global ld/st (`ld.global.v8.b32` / `st.global.v4.u64`)** — sm_100+ only, 32 B-aligned; Triton softmax **1.02–1.09×** bandwidth (4458 vs 4083 GB/s at N=2560). Elementwise/bandwidth-bound.
3. **FA4 software-exp (FMA polynomial) + conditional/threshold softmax rescaling** — sm_100; **1.3× vs cuDNN 9.13, 2.7× vs Triton, 1613 TFLOPS BF16 on B200**; ~10× fewer O-rescalings. Attention.
4. **Split-KV / FlashDecoding** — all archs; **up to 8× end-to-end, 50× attention-kernel** for long-context decode (small B×H). Attention decode.
5. **`cp.reduce.async.bulk[.tensor]` (TMA reduction)** — sm_90+; offloads Split-K / partial-sum reduction to TMA, no mbarrier, `.bulk_group` completion. Reductions/GEMM epilogue.
6. **`ldmatrix.s8.s4`** — PTX 9.4, sm_90a/sm_100f/sm_120f; in-flight INT4→INT8 expansion in one LDSM, removes dequant/unpack. Quantized GEMM.
7. **TMA `im2col` / `gather4` / `scatter4`** — sm_90 (im2col) / sm_100 (gather4/scatter4); hardware im2col for convolution, 4-row gather to L2/SMEM. Convolution.
8. **FA3 block-quantization + incoherent processing (FP8)** — sm_90; **1.5–2.0×, 1.2 PFLOPS FP8, 2.6× lower FP8 error** vs baseline FP8 attention.
9. **CUDA Graphs** — all archs; 2.9 µs kernel: **9.6 → 3.4 µs/launch** (V100). Small/short kernels, repeated launches.
10. **Warp-aggregated atomics via `__match_any_sync` + `__ballot_sync`** — all archs; up to 32× fewer atomics on skewed data. Reductions/histograms.

**Not applicable to sm_90/sm_100/sm_121 (flagged, do NOT use):** PTX 9.4 `applypriority.async.bulk[.tensor]`, `.override::global_address/.override_attribute` on TMA, `.level::eviction_priority` on prefetch, TMA data-validity reporting / fine-grained sync sentinel protocol, `tcgen05.ld.red` (sm_101f/103f only), `spcompress/spdecompress` + `tcgen05.ld.spcompress` (sm_107a), `tcgen05` itself on sm_120/sm_121 (absent — see T11/T25). These need sm_107 (Rubin) or sm_101/103.

**Overlap note:** T40 covered "L2 policy" in concept; §A5–A6 below give the *actionable forms* (`createpolicy`, `__ldcs/__ldcg/__ldlu`, `cudaStreamSetAttribute` access window, `prefetch.global.L2`) the list lacked. T37 covered shuffle reduction; `redux.sync` is a different single instruction. T52 covered 3×TF32; Ozaki (§G3) is the general error-free-transformation scheme (FP16/FP8→FP64/FP32). T17 covered PDL in general; §H3 gives the exact `griddepcontrol` placement that makes it work (and why `launch_pdl=True` alone is a no-op).

---

## Findings

### A. Cross-arch — all sm_90/sm_100/sm_121 (unless noted)

#### A1. `redux.sync` — single-instruction warp reduction (replaces 5-shuffle butterfly)
- **What:** One hardware instruction reduces a warp (add/min/max/and/or/xor). `__reduce_add_sync(mask,v)` etc. in CUDA; PTX `redux.sync.add.s32 d,a,mask;`. Result broadcast to all lanes, not just lane 0.
- **Applies:** Reductions, scans (final warp step), histograms, norm/max. Arch: **int sm_80+ (so all three targets)**; **f32 min/max only sm_100a / sm_100f** (PTX 8.6/8.8, `.abs`/`.NaN` qualifiers same gate). No f64 form.
- **Speedup:** 4.74× in isolation — 1M threads × 64 u32 reductions: butterfly 159.4 µs vs `redux.sync` 33.6 µs (A10G sm_86, cuda-oxide). Negligible if reduction is once at the end of a memory-bound pass; large in inner loops.
- **How to apply:**
  ```cuda
  // int / unsigned only on sm_90/sm_121; f32 needs sm_100a/f
  int warp_sum = __reduce_add_sync(0xffffffffu, my_val);
  int warp_max = __reduce_max_sync(0xffffffffu, my_val);
  // PTX: asm("redux.sync.add.s32 %0,%1,0xffffffff;" : "=r"(s) : "r"(v));
  // f32 (sm_100 only): asm("redux.sync.min.NaN.f32 %0,%1,0xffffffff;" : "=f"(s) : "f"(v));
  ```
  Full converged warp, same mask on all lanes, or UB. For f32 sum on sm_90/sm_121 keep shuffle butterfly; for f32 min/max use integer-bit trick only for non-negative floats.
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§redux.sync); https://nvidia.github.io/cuda-rust/cuda-oxide/advanced/warp-level-programming.html ; https://reubenconducts.github.io/ptx/instruction-set/parallel-synchronization-and-communication/redux-sync.html

#### A2. Warp vote / match — `__ballot/__any/__all_sync`, `__match_any/all_sync`, `__activemask`, `__syncwarp`
- **What:** Vote collapses a warp predicate to one answer; match groups lanes by equal value (bitmask per lane); `__activemask()` returns live-lane mask; `__syncwarp(mask)` reconverges a divergent warp without `__syncthreads()`.
- **Applies:** Early-exit / uniform-branch detection (`__all_sync`/`__any_sync`), stream compaction, warp-aggregated atomics (A3), deduplication, scan. All archs (sm_70+ for match).
- **How to apply:**
  ```cuda
  if (__all_sync(0xffffffffu, x > 0)) { /* whole warp takes fast path, no divergence */ }
  unsigned m = __match_any_sync(0xffffffffu, bin);          // lanes with same bin
  int leader = __ffs(m) - 1;                                 // lowest lane in group
  unsigned live = __activemask(); __syncwarp(live);          // reconverge after branch
  // PTX: vote.sync.all.pred p, pred, 0xffffffff; match.sync.any.b32 m, v, 0xffffffff;
  ```
- **Sources:** CUDA Programming Guide (Warp Vote/Shuffle/Match) https://docs.nvidia.com/cuda/cuda-c-programming-guide/ ; https://ai-infrastructure.net/warp-level-cuda-primitives/ ; Best Practices Table 5: `vote.sync.ballot` 64 (sm_90) / 128 (sm_121) ops/clk/SM — https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html (§12.1)

#### A3. Warp-aggregated atomics (match + ballot + popc)
- **What:** Lanes hitting the same address combine first: one leader does one `atomicAdd(count)` instead of up to 32 atomics; `__shfl_sync` broadcasts the old value, `rank = __popc(mask & lanemask_lt)` gives each lane its offset.
- **Applies:** Histograms, counters, stream compaction, Split-K partial merges, sparse scatter. All archs. Up to 32× fewer atomics on skewed data. Caveat (forum measurement): compiler may already aggregate plain `atomicAdd` — verify in SASS (`ATOMS.POPC.INC`); match version was 30% slower in one duplicate-heavy histogram test, so A/B it.
- **How to apply:**
  ```cuda
  unsigned mask = __match_any_sync(0xffffffffu, k);
  int cnt = __popc(mask), leader = __ffs(mask)-1;
  if ((threadIdx.x & 31) == leader) atomicAdd(&hist[k], cnt);
  // fetch-and-add variant: base = atomicAdd(ctr, __popc(ballot)); base = __shfl_sync(mask, base, leader);
  ```
- **Sources:** https://trentorch.com/cuda/theory/histogram-and-atomics ; https://algorithm.tamnd.com/warp-aggregated-atomics/ ; https://forums.developer.nvidia.com/t/does-cuda-latest-tesla-quadro-accelerate-integer-summations-when-atomicadd-is-used-on-same-shared-memory-address-for-all-threads-of-block/344310

#### A4. Per-access cache hints — `__ldg/__ldca/__ldcg/__ldcs/__ldlu` + `__stcs/__stcg/__stwb`
- **What:** Explicit load/store cache operators (PTX `ld.global.{ca,cg,cs,lu,nc}` / `st.global.{cs,cg,wb}`). `.cs` = streaming/evict-first (one-use data), `.cg` = L2-only bypass L1, `.lu` = last-use, `.nc` = read-only/non-coherent. T40 named the concept; these are the intrinsics.
- **Applies:** Elementwise/streaming (use `__ldcs`/`__stcs` so one-pass data does not evict reused tiles), reused weights (use `__ldca`/`__ldg`), reduction reads. All archs.
- **How to apply:**
  ```cuda
  float a = __ldcs(&x[i]);   // streaming: ld.global.cs — evict-first L1+L2
  float w = __ldcg(&W[i]);   // L2 only: ld.global.cg
  float r = __ldlu(&x[i]);   // last use
  float ro = __ldg(&x[i]);   // ld.global.nc, read-only
  __stcs(&out[i], v);        // streaming store
  // PTX: ld.global.cs.f32 %f, [%rd];  ld.global.L2::evict_first.f32 %f, [%rd]; // PTX 9.4 form
  ```
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§ld/st cache operators); https://www.hackuniversity.dev/cheatsheets/cuda/memory-model ; https://forums.developer.nvidia.com/t/8-0-rc-has-new-global-load-intrinsics-with-explicit-cache-modifiers/43024

#### A5. `createpolicy` + `cp.async.bulk.prefetch[.tensor]` — L2 prefetch with eviction policy
- **What:** `createpolicy.fractional.L2::evict_first/evict_last.b64 policy, 1.0;` creates a 64-bit policy; `cp.async.bulk.prefetch.L2.global[.L2::cache_hint] [src], size, policy;` (and `.tensor` form) prefetches global→L2 only — no SMEM, no correctness guarantee, hint only. Issue one tile ahead of the TMA load.
- **Applies:** GEMM/attention/convolution mainloops where the next K-tile / KV block is known early; reused weights `evict_last`, streaming `evict_first`. **sm_90+** for the base form. (`.level::eviction_priority` variant is sm_107f only — do not use.)
- **How to apply:**
  ```cuda
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(ptr), "r"(bytes), "l"(pol));
  asm("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1,%2}];" :: "l"(tmap), "r"(x), "r"(y));
  ```
- **Sources:** https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/async-copy/cp-async-bulk-prefetch ; https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/async-copy/cp-async-bulk-prefetch-tensor ; https://cudacourseh100.github.io/pages/lesson-5.html

#### A6. `prefetch.global.L1/L2` + L2 access window (`cudaStreamSetAttribute`)
- **What:** (a) Scalar `prefetch.global.L2 [addr];` — one cache line, issue for `addr_next` while computing on current data. (b) Stream-level persisting L2 window: `cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr)` with `base_ptr, num_bytes (< accessPolicyMaxWindowSize), hitRatio, hitProp=cudaAccessPropertyPersisting, missProp=Streaming` — pins a reused window (e.g. weights) in L2 across kernel launches in that stream; tune `hitRatio`.
- **Applies:** (a) elementwise / strided / gather kernels; (b) GEMM/attention with a hot weight/KV window reused across many CTAs. All archs (window: sm_80+).
- **How to apply:**
  ```cuda
  asm("prefetch.global.L2 [%0];" :: "l"(ptr_next));           // scalar, PTX: prefetch.global.L2
  // stream window (host):
  cudaStreamAttrValue v{}; v.accessPolicyWindow.base_ptr=(void*)W; v.accessPolicyWindow.num_bytes=bytes;
  v.accessPolicyWindow.hitRatio=0.8f; v.accessPolicyWindow.hitProp=cudaAccessPropertyPersisting;
  v.accessPolicyWindow.missProp=cudaAccessPropertyStreaming;
  cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &v);
  ```
- **Sources:** Best Practices §10.2.2/10.2.2.1–2 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html ; PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§prefetch/prefetchu)

#### A7. `cp.reduce.async.bulk[.tensor]` — TMA reduction copy (async bulk reduce)
- **What:** Non-blocking reduction of a SMEM tile into global (or peer SMEM) — `ADD/MIN/MAX/INC/DEC/AND/OR/XOR`, types f16/bf16/f32/f64 + int. No mbarrier operand; use `.bulk_group` commit/wait. Tensor form reduces a tile into a tensormap destination.
- **Applies:** Split-K / Stream-K partial-sum merge, multi-CTA reduction epilogue, histogram/global accumulation — replaces read-modify-write atomics + a second kernel. **sm_90+**.
- **How to apply:**
  ```cuda
  // PTX: cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [gptr], [sptr], bytes;
  asm("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0],[%1],%2;" :: "l"(g), "r"(smem_u32), "r"(nbytes));
  asm("cp.async.bulk.commit_group; cp.async.bulk.wait_group.read 0;");
  // tensor: cp.reduce.async.bulk.tensor.2d.global.shared::cta.bulk_group.add.f32 [tmap,{x,y}], [sptr];
  ```
- **Sources:** https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/async-copy/cp-reduce-async-bulk ; https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html (`cp_async_bulk_tensor_reduce`)

#### A8. `st.async` / `red.async` / `st.bulk` — async stores & reductions (no load round-trip)
- **What:** `st.async.weak.shared::cluster [dst],[mbar]` stores 16 B into a peer CTA's SMEM and signals its mbarrier on completion (DSMEM producer→consumer handoff without `__syncthreads`/atomics); `red.async` same with a reduction op; `st.async.release.global` is a release store to global/MMIO; `st.bulk` (sm_100) is a weak bulk SMEM store.
- **Applies:** Cluster kernels (T06) — cross-CTA tile handoff, Split-K flag/partial delivery, persistent-kernel work queues. sm_90+ (`st.bulk` sm_100+).
- **How to apply:**
  ```cuda
  asm("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128 [%0], %1, [%2];" :: "r"(peer_smem), "l"(val128), "r"(mbar));
  // PTX: red.async.shared::cluster.mbarrier::complete_tx::bytes.add.u32 [dst], val, [mbar];
  ```
- **Sources:** https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/st-async ; PTX ISA 9.3 notes https://docs.nvidia.com/cuda/archive/13.3.0/parallel-thread-execution/index.html

#### A9. `multimem.ld_reduce / .st / .red` (+ async bulk forms) — NVSwitch switch-reduce/broadcast
- **What:** One instruction on a *multimem* (multicast) address touches all GPUs in an NVLS group: `multimem.ld_reduce.add.f32` loads from every GPU and the NVSwitch reduces; `multimem.st` broadcasts one store to all; `multimem.red` reduces into all copies. `.acc::f32/.acc::f16`, `.v2/.v4/.v8`, FP8 types on sm_100f. Async: `multimem.cp.async.bulk`, `multimem.st.async`, `multimem.red.async` (PTX 9.3).
- **Applies:** Multi-GPU only (needs NVSwitch/NVLS, GB200/NVL72-class; **not** single-GPU LeetGPU kernels — flag as out-of-scope for single-device, in-scope if the harness ever runs multi-GPU). Fused all-reduce+GEMM epilogue, one-shot AR.
- **How to apply:** `multimem.ld_reduce.acquire.gpu.global.add.f32 d, [multimem_ptr];` — address must be created via `cuMulticast` / `cudaMulticast` APIs (Programming Guide, multimem section); never use plain `ld/st` on it.
- **Sources:** https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/multimem-ld-reduce-st-red ; https://docs.nvidia.com/cuda/parallel-thread-execution/

#### A10. Cooperative Groups grid sync + cluster sync
- **What:** `cg::this_grid().sync()` synchronizes *all* blocks in one kernel (replaces kernel-boundary sync for iterative solvers / multi-phase reductions); requires `cudaLaunchCooperativeKernel` + co-residency check (`cudaDevAttrCooperativeLaunch`, `cudaOccupancyMaxActiveBlocksPerMultiprocessor`). `cg::this_cluster().sync()` / `barrier.cluster.arrive/wait` is the cluster analogue; `cg::tiled_partition<32>` gives named sub-warp tiles with their own `sync()`.
- **Applies:** Iterative reduction/scan (Jacobi, multi-pass scan without relaunch), fused multi-phase kernels. All archs (grid sync sm_60+).
- **How to apply:**
  ```cuda
  #include <cooperative_groups.h>
  namespace cg = cooperative_groups;
  __global__ void k(float* d){ cg::grid_group g = cg::this_grid(); /* phase 1 */ g.sync(); /* phase 2 */ }
  // host: cudaLaunchCooperativeKernel((void*)k, grid, block, args, 0, stream); // grid <= resident blocks
  ```
- **Sources:** https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/cooperative-groups.html

#### A11. CUDA Graphs + concurrent streams
- **What:** Capture a fixed sequence once (`cudaStreamBeginCapture` → launches/copies → `cudaStreamEndCapture` → `cudaGraphInstantiate`) and replay with one `cudaGraphLaunch`. Removes per-launch CPU/dispatch overhead. Separately, non-default streams + `concurrentKernels` let independent kernels overlap.
- **Applies:** Short kernels / many small launches (elementwise, reductions, decode steps) replayed many times with stable pointers. **Not** a per-kernel speedup — only launch overhead.
- **Speedup:** NVIDIA blog (V100): 2.9 µs kernel, 9.6 µs/launch with sync → 3.4 µs with a graph. Together AI (Nov 2026, H100 Llama-1B decode): torch.compile + Graphs + PDL = 975 tok/s vs 990 megakernel (98%).
- **How to apply:**
  ```cuda
  cudaStreamBeginCapture(stream); k1<<<g,b,0,stream>>>(); k2<<<g,b,0,stream>>>(); cudaStreamEndCapture(stream,&graph);
  cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
  cudaGraphLaunch(exec, stream);  // replay; use cudaGraphExecKernelNodeSetParams to update args
  ```
- **Sources:** https://developer.nvidia.com/blog/cuda-graphs ; Best Practices §11.5 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

#### A12. `nanosleep.u32` — low-power spin-wait backoff
- **What:** `nanosleep.u32 t;` suspends a thread ~[0,2t] ns (max 1 ms), warp wakes together. Use inside mbarrier/cluster/flag spin loops instead of a tight poll — cuts issue-slot + power burn and lets other warps run; ptxas itself emits NANOSLEEP in the `tcgen05.alloc` retry loop.
- **Applies:** Persistent kernels, producer/consumer flag polling, cluster arrive/wait loops. All archs sm_70+.
- **How to apply:** `asm volatile("nanosleep.u32 %0;" :: "r"(100)); // ~100ns backoff, exponential: 32,64,128...` inside `while(!mbarrier.try_wait(...))` loop.
- **Sources:** https://reubenconducts.github.io/ptx/instruction-set/miscellaneous/nanosleep.html ; PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/

#### A13. Named barriers + `bar.warp.sync` — sub-block synchronization without full `__syncthreads()`
- **What:** `bar.sync id, count;` (PTX `barrier.sync`) synchronizes only `count` threads on barrier `id` (1–15) — e.g. sync only the 2 consumer warpgroups, or only the producer warpgroup, without stalling the other role. `bar.warp.sync mask;` / `__syncwarp(mask)` syncs one warp. CUTLASS wraps as `NamedBarrier`.
- **Applies:** Warp-specialized kernels (T04/T09) — role-group phase alignment cheaper than block-wide barrier. All archs.
- **How to apply:** `asm("bar.sync 8, 256;"); // barrier 8, 256 threads (2 consumer WGs)` ; `__syncwarp(0xffffffffu);`
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§barrier/bar); https://deependujha.github.io/red-arrow/cuda/09-ptx/08-warp-specialization/

#### A14. Packed SIMD arithmetic — `f16x2/bf16x2`, `__hadd2/__hfma2`, DP4A, `v*` SIMD, `lop3/prmt`
- **What:** One 32-bit instruction does 2× f16/bf16 (or 4× int8 via `__dp4a(a,b,c)` = dot-product of 4×u8 + u32 accumulate; `vadd2/vsub2/vabsdiff2/vmax2` etc.). Best Practices: use `half2`/`__nv_bfloat162` + `__hadd2/__hsub2/__hmul2/__hfma2` — "two operations in a single instruction". `prmt.b32` permutes bytes across two registers (packing/unpacking workhorse); `lop3.b32` is a 3-input logic op (one instruction for arbitrary bitwise truth table).
- **Applies:** Elementwise / activation / quantization / int8 dot-products without tensor cores; epilogues. All archs (f16x2 sm_80+ throughput 128/clk/SM on sm_90 per Best Practices Table 5).
- **How to apply:**
  ```cuda
  __half2 a2 = __halves2half2(a0,a1); __half2 r = __hfma2(a2,b2,c2);   // 2 FMAs / instr
  int d = __dp4a(packed_a, packed_b, c);                               // 4x int8 MAC
  asm("prmt.b32 %0,%1,%2,%3;" : "=r"(d) : "r"(a),"r"(b),"r"(sel));
  ```
- **Sources:** Best Practices §12.1 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html ; PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/

#### A15. Instruction-level micro-optimizations from Best Practices §12 (compiler directives)
- **What:** (a) `-ftz=true`, `-prec-div=false`, `-prec-sqrt=false` (or `__fdividef(x,y)`, explicit `rsqrtf()` — `1/sqrtf` only folds to `rsqrtf` when both prec flags are false); (b) signed loop counters (unsigned overflow semantics block strength reduction); (c) replace div/mod by shifts/masks when divisor is a power of 2 (int div/mod cost up to ~20 instructions); (d) `pow(x,1/4)=rsqrt(rsqrt(x))`, `x^(1/3)` via `cbrt/rcbrt` table; (e) `f`-suffixed float constants to avoid double→float converts; (f) warp-divergence aligned to warp boundaries (`cond` on `threadIdx/warpSize` only).
- **Applies:** All kernel types, hot inner loops. All archs. These are *in addition to* T43 (fast math) — T43 named the idea; these are the exact flags/intrinsics the guide prescribes.
- **How to apply:** `nvcc -ftz=true -prec-div=false -prec-sqrt=false`; `float r = __fdividef(x,y); float s = rsqrtf(x); for (int i=0;i<n;i++)` (signed `int`, not `unsigned`); `i>>k` / `i&(n-1)` for power-of-2 div/mod.
- **Sources:** Best Practices §12.1–12.1.8 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

#### A16. `__restrict__` + `const` + coalescing discipline (32 B transactions)
- **What:** Best Practices "High Priority": warp accesses coalesce into (# 32 B sectors touched) transactions; misaligned/strided access multiplies transactions. `const __restrict__` pointers let the compiler prove read-only/no-alias and emit `LDG`/vectorized loads.
- **Applies:** Every global-memory kernel, esp. elementwise/reduction/convolution. All archs.
- **How to apply:** `kernel(const float* __restrict__ in, float* __restrict__ out)`; thread `i` reads `in[i]` (consecutive lanes → consecutive addresses); pad/align tile starts to 32 B; avoid stride-2/stride-N patterns (see Best Practices Figs. for offset/stride copy slowdowns).
- **Sources:** Best Practices §10.2.1 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

#### A17. L1/shared carveout tuning — `cudaFuncSetAttribute(PreferredSharedMemoryCarveout)` / `cudaFuncSetCacheConfig`
- **What:** On H100/B200/GB10 L1 and SMEM share one pool. Set carveout % (or `cudaFuncCachePreferShared` / `PreferL1`) per kernel so a big-SMEM GEMM gets max SMEM while an L1-hungry elementwise kernel gets max L1. Only a hint; changing it can insert a device-side sync.
- **Applies:** SMEM-heavy GEMM/attention (prefer shared) vs L1-heavy elementwise/reduction (prefer L1). All archs. Distinct from T22 (128 KB budget) — this is the *split* of the unified pool.
- **How to apply:** `cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100); // 0..100, % for SMEM` (host, once); or `cudaFuncSetCacheConfig(k, cudaFuncCachePreferShared);`
- **Sources:** https://docs.nvidia.com/cuda/archive/13.4.1/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html

#### A18. `tensormap.replace` — device-side TMA descriptor patching
- **What:** Patch a 128 B tensormap *in-kernel* (global address / dim / stride / swizzle, incl. 96 B swizzle in PTX 8.8) instead of rebuilding it on the host per expert/tile: stage descriptor to SMEM (`cp.async.bulk`), `tensormap.replace.tile.*`, `tensormap.cp_fenceproxy` + `fence.proxy.tensormap::generic.release/acquire`. CUTLASS 4.8 does SMEM-staged updates for grouped GEMM.
- **Applies:** Grouped/MoE GEMM (per-expert base pointer), variable-shape / pointer-array GEMM, paged-KV attention. sm_90+ (96 B swizzle: sm_100f/101f/120f per PTX 8.8 Table 73).
- **How to apply:**
  ```cuda
  // PTX (from PTX ISA / CUTLASS tensormap_replace):
  // tensormap.replace.tile.global_address.shared::cta.b1024.b64 [sTmap], newAddr;
  // tensormap.replace.tile.global_dim.shared::cta.b1024.b32    [sTmap], 0, newDim;
  // tensormap.cp_fenceproxy.global.shared::cta.tensormap::generic.release.gpu.sync.aligned [gTmap],[sTmap],128;
  // fence.proxy.tensormap::generic.acquire.gpu [gTmap], 128;
  ```
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§tensormap.replace); https://docs.nvidia.com/cutlass/latest/CHANGELOG.html (§4.8/4.9); https://huangxt.com/wiki/cuda/nvidia-rubin (§In-flight TMA descriptor update)

#### A19. `cp.async.bulk` variants not in T02/T07 — `.shared::cta` destination, `.cp_mask`/byteMask, `bulk_group` vs mbarrier
- **What:** (a) PTX 8.6 adds `.shared::cta` as TMA destination — a plain (non-cluster) copy, avoids the cluster address window / `mapa` overhead when the destination is the issuing CTA. (b) `.cp_mask` + byteMask operand copies a *partial* tile (ragged edge) in one TMA op instead of a scalar tail loop. (c) `bulk_group` completion (`commit_group`/`wait_group`) is the light-weight alternative to mbarrier when only coarse batching is needed.
- **Applies:** (a) all TMA loads on sm_90+ when no multicast/DSMEM needed; (b) ragged GEMM/attention edges; (c) streaming copies. sm_90+.
- **How to apply:** `cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [dst],[tmap,{x,y}],[mbar];` ; `cp.async.bulk.global.shared::cta.bulk_group [dst],[src],size; cp.async.bulk.commit_group;`
- **Sources:** PTX ISA 8.6 notes https://ptx.poole.ai/docs/13-release-notes/changes-8x ; https://docs.nvidia.com/cuda/parallel-thread-execution/

### B. sm_90 H100-specific

#### B1. DPX — dynamic-programming instructions (`vimax3/vimin3/vimnmx/viaddmax/viaddmin`, `vibmax` etc.)
- **What:** Single-instruction 3-way min/max and fused add-then-min/max on s32/u32, short2 (16-bit ×2) and half2. 128 ops/cycle/SM for 16-bit types.
- **Applies:** DP / min-plus (tropical) semiring, Smith-Waterman / Needleman-Wunsch, Floyd-Warshall, graph / scan-like recurrences — i.e. reduction/scan kernels with min-plus structure. **sm_90+ only** (Hopper-exclusive per cuda-oxide; also present sm_100/sm_121 per Best Practices Table 5: DPX 64 on sm_90, 128 on sm_121 for 2-operand forms).
- **Speedup:** 7× vs discrete ops on SM80 (cuda-oxide); measured 11 TOPS (u16/u32 Floyd-Warshall, Needleman-Wunsch) and 27 TOPS (i32 Smith-Waterman) on H200 (less_slow.cpp).
- **How to apply:** `asm("vimax3.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a),"r"(b),"r"(c)); // d=max(a,max(b,c))` ; `viaddmax.s32 d,a,b,c; // d=max(a+b,c)` ; CUDA exposes via `__vimax3_s32` family in `sm_90_intrinsics.h` / `<cuda/std/...>` — check header for exact name, else inline PTX.
- **Sources:** https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html (§1.4.1.5); Best Practices Table 5 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html ; https://github.com/nvlabs/cuda-oxide/issues/338 ; https://github.com/ashvardanian/less_slow.cpp/releases/tag/v0.11.0

#### B2. FP8 WGMMA block-quantization + incoherent processing (FlashAttention-3)
- **What:** FP8 GEMM with *per-block* scales (not per-tensor) + incoherent processing (random orthogonal / Hadamard-like mixing) to tame outliers, bridging WGMMA's FP8-operand / FP32-accumulator layout mismatch.
- **Applies:** Attention (QK/PV) and GEMM in FP8 on sm_90. **1.5–2.0× vs FA2, 740 TFLOPS FP16 (75%), ~1.2 PFLOPS FP8 on H100; 2.6× lower numerical error than baseline FP8 attention.**
- **How to apply:** Quantize each K/V block to FP8 with its own scale before WGMMA; apply incoherent transform to Q/K before quantization; dequantize/scale the FP32 accumulator per block in the epilogue. (Algorithmic — implement in the FA3 style, not a single intrinsic.)
- **Sources:** https://arxiv.org/html/2407.08608v2/

#### B3. Interleaving softmax under async WGMMA (FA3 2-stage pipeline)
- **What:** Rework the FA recurrence so softmax (exp, row-max/sum, rescale) on block *i* runs on CUDA cores *while* WGMMA computes block *i+1* — the two-stage version removes the sequential softmax↔GEMM dependency.
- **Applies:** Attention on sm_90. Part of the 1.5–2.0× FA3 gain above. Distinct from T36 (online softmax math) and T04 (warp specialization) — this is the *dependency-breaking reschedule*.
- **Sources:** https://arxiv.org/html/2407.08608v2/

#### B4. DeepGEMM fine-grained scaling + Nc=128 FP32 promotion
- **What:** Activations scaled per 1×128 tile, weights per 128×128 block (UE8M0/FP32 scales); on sm_90 the WGMMA accumulator is only ~FP22-precise, so promote the partial sum to a full FP32 CUDA-core accumulator every Nc=128 K-columns (4× WGMMA n=32) to stop precision drift. JIT-compile (NVRTC) per shape; grouped/MoE GEMM in one launch.
- **Applies:** FP8 GEMM / MoE grouped GEMM on sm_90 (sm_100 path uses native UE8M0 in `tcgen05.mma` + full-FP32 TMEM accumulators, no promotion needed).
- **Speedup:** ~1550 TFLOPS FP8 on H800 (~90% of peak).
- **How to apply:** `// every 4 WGMMA: acc_fp32 += acc_wgmma; acc_wgmma = 0;` in the K-loop; scales as `uint32` packed UE8M0 on sm_100.
- **Sources:** https://notes.ma7.dev/deepgemm/ ; https://github.com/deftruth/kernel-pilot/blob/HEAD/knowledge/sources/blogs/deepgemm.md

#### B5. `ldmatrix.s8.s4` — in-flight INT4→INT8 expanding load (PTX 9.4)
- **What:** `ldmatrix.sync.aligned.m8n16.x{1,2,4}.s8.s4 r,[p];` loads packed INT4 from SMEM and sign-extends to INT8 in the fragment in *one* LDSM — no unpack/dequant sequence.
- **Applies:** W4A8 / INT4-quantized GEMM (Marlin-style) feeding `mma.m16n8k32.s8`. **sm_90a, sm_100f, sm_110f, sm_120f** (PTX 9.4; verified by ptxas/nvdisasm, CUDA 13.4 preview — gate on `__CUDA_ARCH_FAMILY_SPECIFIC__` / CUDA ≥13.4).
- **How to apply:** Replace `frag_b_quant` plain load + dequant with `ldmatrix.m8n16.x4.s8.s4`; B must be K-major in SMEM, only `m8n16`, no `.trans`.
- **Sources:** https://github.com/vllm-project/vllm/issues/49529

### C. sm_100 B200-specific

#### C1. Software-emulated exp on FMA + conditional/threshold softmax rescaling (FlashAttention-4)
- **What:** SFU (`MUFU.EX2`, 16/cycle/SM) and SMEM bandwidth did *not* scale on B200 while tensor cores went 1→2.25 PFLOPS. FA4 replaces `ex2.approx` with a polynomial (cubic/Horner, ~3 FMAs) on FMA units, and rescales O only when the row-max moves by more than a threshold (dedicated correction warps) — ~10× fewer rescalings.
- **Applies:** Attention/softmax on sm_100. **Up to 1.3× vs cuDNN 9.13, 2.7× vs Triton, 1613 TFLOPS BF16 (71% util.) on B200.**
- **How to apply:**
  ```cuda
  // polynomial exp (FA4 style, small head-dim): exp2 via Horner cubic on FMA, not ex2.approx
  float e = fmaf(fmaf(fmaf(c3,x,c2),x,c1),x,c0); // then scale by log2(e) factor as needed
  // conditional rescale: if (m_new - m_old > THRESH) { O *= exp(m_old-m_new); m_old = m_new; } // else skip
  ```
  Five warp roles in FA4: load (TMA), MMA, softmax (8 warps), correction (4 warps), epilogue.
- **Sources:** https://arxiv.org/html/2603.05451v1 ; https://www.together.ai/blog/flashattention-4 ; https://github.com/mars-compute-ai/specialized_fa_kb/blob/HEAD/L2_Scheduling_Pipelining_Level/fa4_warp_roles/skill.md

#### C2. TMEM as the exchange point + early-P release + `tcgen05.shift` / `tcgen05.cp` / `tcgen05.ld.red`
- **What:** FA4 keeps S/P/O in TMEM so MMA, softmax and correction warps share state without register round-trips; P is handed to PV *before* the whole tile is written; `tcgen05.cp` copies TMEM↔SMEM, `tcgen05.shift` shifts TMEM rows/cols (re-layout without a reload), `tcgen05.ld.red` loads from TMEM *with* a row reduction (min/max/add) in one op.
- **Applies:** Attention/GEMM on sm_100 (TMEM instructions are sm_100f/101f; `tcgen05.ld.red` is sm_101f/103f only — verify target before using on plain sm_100). Backward pass: TMEM intermediates + 2-CTA MMA halve atomic reductions and SMEM traffic (FA4).
- **How to apply:** `tcgen05.ld.red.min.f32` / `tcgen05.cp` via `cuda::ptx::tcgen05_*` (libcu++) or CUTLASS `SM100_TMEM` atoms; see CUTLASS `PipelineTmaUmma` / `PipelineUmmaAsync`.
- **Sources:** https://docs.nvidia.com/cuda/parallel-thread-execution/ (§tcgen05.*); https://supercharleszhu.github.io/posts/2026-11-26-00/ ; https://ptx.poole.ai/docs/13-release-notes/changes-8x

#### C3. 256-bit global load/store (`ld.global.v8.b32` / `st.global.v4.u64`)
- **What:** PTX 8.8, **sm_100+ only** (error on sm_90: "requires .target sm_100 or higher"), 32 B alignment required. One thread moves 32 B per instruction — halves instruction count for streaming tiles.
- **Applies:** Bandwidth-bound elementwise / softmax / copy / epilogue on sm_100 (and sm_121? — PTX says sm_100+, and sm_121 is in the 12x family; verify with ptxas for sm_121a — the Triton work targets sm_100).
- **Speedup:** Triton softmax PR #9671: 256-bit vs 128-bit **1.02–1.09×** GB/s (e.g. N=2560: 4083 → 4458 GB/s).
- **How to apply:** `asm("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];" : "=r"(a0),... : "l"(ptr));` — pointer must be 32 B-aligned (`tl.max_contiguous`/`tl.multiple_of` in Triton, `alignas(32)` in CUDA).
- **Sources:** https://github.com/triton-lang/triton/pull/9671 ; https://forums.developer.nvidia.com/t/nvcc-compilation-failed-for-st-global-v4-u64/340242 ; PTX ISA 8.8 https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html

#### C4. Packed scalar math — `add/sub/mul/fma` on `.f16x2/.bf16x2/.f32x2` and FP8/FP6/FP4 ×4 (PTX 9.4)
- **What:** PTX 9.4 adds packed types to scalar arithmetic: 2-way f16/bf16, 2-way f32 (`.f32x2`, 64-bit reg), and 4-way FP8/FP6/FP4 — SIMD elementwise math without tensor cores. Also `cvt` with `.scaled::n1::ue8m0` (scale by UE8M0 in the convert) and `.rs` stochastic rounding.
- **Applies:** Elementwise / activation / quantize-dequantize epilogues on sm_100f (family-specific; check per-instruction Target ISA Notes — packed FP8 math needs the target's support matrix).
- **How to apply:** `fma.rn.f16x2 %r, %r1, %r2, %r3;` ; `add.rn.e4m3x4 %r, %r1, %r2;` ; `cvt.rn.satfinite.e4m3x2.f32` for quantize, `cvt.rs...` for stochastic rounding (extra `rbits` operand).
- **Sources:** PTX ISA 9.4 https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html (§1.3); https://ptx.poole.ai/docs/13-release-notes/changes-9x

#### C5. TMA `.tile::gather4` / `.tile::scatter4` (sm_100)
- **What:** 2D TMA mode that gathers/scatters **4 rows** in one instruction: `cp.async.bulk.tensor.2d...tile::gather4 [dst],[tmap,{col,row0,row1,row2,row3}],[mbar];` — for non-contiguous row sets (paged/blocked KV, strided gathers). Also `.tile::gather4` on the prefetch form.
- **Applies:** Attention with paged/blocked KV, sparse-row GEMM, convolution. **sm_100+** (PTX 8.6).
- **How to apply:** CUTLASS: `SM100_TMA_LOAD_2D_GATHER4::copy(..., crd0, crd1_i0, crd1_i1, crd1_i2, crd1_i3)`; note PTX doc vs CUTLASS coordinate order was disputed — trust CUTLASS/CuTe and test.
- **Sources:** https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_cpasync.html ; http://forums.developer.nvidia.com/t/clarify-dimension-ordering-for-sm100-tma-tile-gather4-tile-scatter4-coordinates/377212

#### C6. `tcgen05.mma` new shapes / scale-vector sizes (PTX 8.8)
- **What:** `scale_vectorsize .block16/.block32` and K=96 for `tcgen05.mma`; new TMEM shapes `.16x64b/.16x128b/.16x256b/.32x128b/.64x128b/.128x256b/.128x128b` etc. (sm_100f/101f).
- **Applies:** GEMM/attention with MXFP4/MXFP8 block scaling where 16/32-element scale granularity matches the model; larger-K MMA. sm_100f.
- **Sources:** PTX ISA 8.8 https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html (§1.3, Table 73)

### D. sm_121 GB10 / DGX Spark-specific

#### D1. `mma.sync` + `ldmatrix`/`stmatrix` as the tensor-core path (no WGMMA/tcgen05 on sm_120/121)
- **What:** tcgen05 is **absent on sm_120/sm_121** (PTXAS reverse-engineering: gated by SM check). The fast tensor path on GB10 is warp-level `mma.sync.aligned.m16n8k16` (f16/bf16/tf32/FP8) fed by `ldmatrix` (SMEM→fragment layout, incl. `.trans`) and drained by `stmatrix` (fragment→SMEM, 128-bit aligned, avoids the strided scalar epilogue that shows up as non-coalesced in ncu). PTX 8.8 adds `ldmatrix/stmatrix` shapes `.m16n8/.m16n16/.m8n16` + `.b8` on sm_100f/101f/**120f** — compile GB10 kernels for **sm_121f** (family-specific) to use them.
- **Applies:** GEMM/attention/convolution on sm_121. This is the *replacement* for T01/T11 on GB10, not a duplicate.
- **How to apply:**
  ```cuda
  asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_u32));
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};");
  asm("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" :: "r"(smem_u32), "r"(d0),"r"(d1),"r"(d2),"r"(d3));
  ```
- **Sources:** https://gh.evko.io/crucible-notes/ptxas/targets/tcgen05.html ; PTX ISA 8.8 https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html ; https://deependujha.github.io/red-arrow/cuda/09-ptx/06-ptx-tensor-core-mma-wgmma/

#### D2. FP4 on GB10 needs `sm_121f` (family-specific target) + `mma.sp` sparse forms
- **What:** T24 noted FP4 needs sm_121f. Actionable form: compile with `-gencode arch=compute_121f,code=sm_121f` (PTX 8.8 family target) to unlock `mma{.sp}` with `.e3m2/.e2m3/.e2m1` + `.kind/.block_scale/.scale_vec_size`, and `cvt` with `.e2m1x2/.e3m2x2/.e2m3x2/.ue8m0x2`. Plain `sm_121` will refuse these. `mma.sync...sp` is the 2:4 sparse tensor-core form (see §G1).
- **Applies:** FP4/FP6 quantized GEMM on GB10.
- **Sources:** PTX ISA 8.8 https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html (Table 73)

#### D3. GB10 unified-memory / bandwidth-bound tuning (actionable forms)
- **What:** T23 named the bottleneck. Actionable forms from the docs: (a) prefer `__ldcs`/`__stcs` + `cudaStreamSetAttribute` streaming window so one-pass data never pollutes the small L2; (b) `cudaFuncSetAttribute(PreferredSharedMemoryCarveout, …)` to give SMEM-heavy tiles the full unified pool; (c) 256-bit ld/st if ptxas accepts it for sm_121 (verify — PTX says sm_100+, §C3); (d) keep tiles in SMEM/TMA and fuse (T34) — on GB10 the win is *avoiding* a global round-trip, not tensor-core rate.
- **Sources:** Best Practices §10 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

### E. Attention-specific (all archs unless noted)

#### E1. Split-KV / FlashDecoding — parallelize decode over the KV dimension
- **What:** Partition KV into S chunks, one CTA per (batch, head, split); each computes local (m_i, l_i, O_i) with online softmax, then a light log-sum-exp merge kernel combines them: `m*=max m_i; O = Σ O_i·exp(m_i−m*) / Σ l_i·exp(m_i−m*)`. Fixes decode where B×H ≪ #SMs (e.g. B=1,H=32 → 32 CTAs on 132 SMs, 88% idle).
- **Applies:** Decode attention, long context, small batch. All archs. Adaptive `num_splits` by B×H, S, SM count; works with paged KV (each split handles a page-table range).
- **Speedup:** FlashDecoding blog: **up to 8× end-to-end, 50× attention-kernel** for long-context decode (A100-era claim); vLLM-metal split-KV PR: −34.6% TPOT at conc=1, 8K context (different hardware, indicative).
- **How to apply:** Grid `(B*H*S,)`; split size 128–256 tokens; partials `(m,l,O)` to global scratch; second kernel (or cooperative-groups grid sync, §A10) merges with LSE.
- **Sources:** https://www.llms.blog/posts/flash-decoding-mathematical-foundations-split-kv-parallelism-online-softmax-reduction-and-serving-latency-optimization ; https://github.com/mars-compute-ai/specialized_fa_kb/blob/HEAD/L2_Scheduling_Pipelining_Level/split_kv_decode_scheduling/skill.md ; https://github.com/vllm-project/vllm-metal/pull/437

#### E2. Paged / blocked KV handling (TMA gather4 + block tables)
- **What:** KV stored in fixed-size pages/blocks with a block table; the kernel loads a block via its table entry instead of assuming contiguity. On sm_100 use `tile::gather4` (§C5) to fetch 4 rows/pages in one TMA op; on sm_90 use one TMA load per block with the block-table address.
- **Applies:** Decode/prefill attention with paged KV (vLLM/FlashInfer style). All archs.
- **Sources:** https://github.com/mars-compute-ai/specialized_fa_kb/blob/HEAD/L2_Scheduling_Pipelining_Level/split_kv_decode_scheduling/skill.md (§Paged KV compatibility)

#### E3. MLA — low-rank latent KV + matrix absorption (model-arch change, not a drop-in kernel)
- **What:** Cache one low-rank latent `c^KV` (d_c=512) + decoupled RoPE key per token instead of per-head K/V (93.3% smaller KV cache); fold W^UK into Q and W^UV into O (absorption) so full K/V never materialize; compute RoPE and non-RoPE scores separately and sum.
- **Applies:** Decode-bound LLM attention *only if the model was trained with MLA* (DeepSeek-V2/V3/R1). **Not** applicable to a generic LeetGPU attention kernel with fixed MHA weights — include only for MLA-shaped problems.
- **Speedup:** MLA inference patch: **20.4× single-request, 3.63× batched-32 decode on A100**; KV/token ~70 KB vs 516 KB (LLaMA-3.1 405B).
- **Sources:** https://huggingface.co/deepseek-ai/DeepSeek-V2-Chat/commit/b6ce8bd086a79c3ea6070bb09f581d7b653dcce2 ; https://www.technolynx.com/post/multi-head-latent-attention-mla-how-deepseek-cuts-kv-cache-memory/ ; https://ai-infrastructure.net/flashattention-mla/

#### E4. FP8 KV cache + FP8 attention (decode)
- **What:** Quantize KV to FP8 (E4M3) — halves KV bandwidth, doubles KV capacity, enables FP8 tensor cores in decode attention.
- **Applies:** Decode attention on sm_90/sm_100. SGLang/GB200: FP8 attention + NVFP4 MoE gave **3.8× prefill / 4.8× decode** vs H100 config (system-level, not kernel-only).
- **Sources:** https://www.winzheng.com/en/review/gb200-nvl72-deepseek-optimization-throughput

### F. Reduction / scan / elementwise-specific

#### F1. `redux.sync` (see §A1) — primary reduction primitive; `__shfl_up_sync` scan (see T37 for shuffle scan, new here: `redux` for the final step)
#### F2. `cp.reduce.async.bulk` (see §A7) — TMA-offloaded reduction merge
#### F3. Warp-aggregated atomics (see §A3)
#### F4. DPX min-plus (see §B1) — scan/DP recurrences
#### F5. Grid-sync multi-phase reduction (see §A10) — one kernel, `grid.sync()` between phases, instead of 2 launches
#### F6. `tcgen05.ld.red` (sm_101f/103f only — NOT sm_90/100/121; listed for completeness, do not use on targets)
- **What:** Load TMEM with an in-flight row reduction. If a future target adds it, it replaces a TMEM→register load + separate reduce.
- **Sources:** PTX ISA 8.8 https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html

### G. Low-precision / sparsity

#### G1. 2:4 structured sparsity — `mma.sync...sp` / `wgmma...sp` / `tcgen05.mma.sp` + `spcompress`
- **What:** In every 4 consecutive weights along K, ≥2 are zero; store only the non-zero half + 2-bit metadata; sparse tensor cores skip the zeros (2× math throughput in theory). PTX: `mma.sync.aligned.m16n8k32.row.col.f32.f16.f16.f32.sp` / `wgmma.mma_async...sp` / `tcgen05.mma.sp`. `spcompress`/`spdecompress` (PTX 9.4, sm_107a) compress in SMEM/global.
- **Applies:** GEMM where weights can be pruned 2:4 (needs retraining/fine-tuning to recover accuracy). sm_80+ for mma.sp; sm_90a wgmma.sp; sm_100 tcgen05.mma.sp.
- **Speedup (measured, sobering):** NVIDIA claim 2×; cuSPARSELt tops out ~1.6× (torchao); real sparse GEMMs 1.1–1.4×; on H100 cuSPARSELt was *slower* than dense (0.31–0.76×) at several batch sizes in one lab test — only wins at small batch / memory-bound shapes. Accuracy cost is real (magnitude 2:4 pruning destroyed perplexity without fine-tuning).
- **Sources:** https://www.spheron.network/blog/myth-nvidia-s-2-4-sparsity-doubles-your-inference-throughput/ ; https://system.tangentbyte.com/learn/other-compression ; https://temperature2.com/p/2026-07-26-did-you-know-structured-pruning/

#### G2. Ozaki scheme — error-free-transformation high-precision GEMM on low-precision tensor cores
- **What:** Split FP64/FP32 matrices into multiple FP16/FP8 (or INT8) slices so each slice product is error-free; sum slice GEMMs in FP32/FP64. Achieves DGEMM/SGEMM accuracy (even correctly-rounded) on tensor cores.
- **Applies:** FP64/FP32 GEMM on sm_90/sm_100/sm_121 where native FP64 is slow/absent (GB10). Cost = (#slices)² GEMMs; grows with K and dynamic range — block the inner dimension to control slice count.
- **Speedup:** DGEMM-equivalent 980 GFLOPS vs 539 GFLOPS cuBLAS DGEMM on Titan RTX (random data, dynamic range 1e9, 2020 paper); FP8-TC Ozaki on Blackwell RTX in 2025 paper.
- **Sources:** https://arxiv.org/html/2508.00441v3 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351/ ; https://www.hpcwire.com/2025/04/17/have-you-heard-about-the-ozaki-scheme-you-will/

#### G3. `cvt` stochastic rounding (`.rs`) + scaled convert (`.scaled::n1::ue8m0`)
- **What:** `cvt.rs...` takes an extra random-bits operand for stochastic rounding (unbiased quantization, better for training/quantized GEMM); `cvt.scaled::n1::ue8m0` applies a UE8M0 microscale during conversion (MXFP path) in one instruction.
- **Applies:** Quantization/dequantization epilogues, FP8/FP4 GEMM. PTX 9.4, family-specific targets — check per-type Target ISA Notes.
- **Sources:** PTX ISA 9.4 https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html (§1.3, §cvt)

### H. Profiling-driven / launch / memory-system

#### H1. `cudaOccupancyMaxPotentialBlockSize` / `cudaOccupancyMaxActiveBlocksPerMultiprocessor` — runtime launch-config search
- **What:** Query the driver at runtime for the block size / grid size that maximizes occupancy for *this* kernel + *this* SMEM size, instead of hard-coding. T29 named occupancy; this is the API that automates it.
- **Applies:** All kernels with variable SMEM / shape-dependent configs. All archs.
- **How to apply:** `cudaOccupancyMaxPotentialBlockSize(&minGrid,&block, kernel, smemBytes, 0); kernel<<<minGrid, block, smemBytes>>>();`
- **Sources:** https://docs.nvidia.com/cuda/archive/13.4.1/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html ; Best Practices §11.1 https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html

#### H2. Fine-grained PDL placement — `griddepcontrol.launch_dependents` / `griddepcontrol.wait` (the part T17 missed)
- **What:** PDL only helps if the *producer* emits `griddepcontrol.launch_dependents` at its tail and the *consumer* waits with `griddepcontrol.wait` / `cudaGridDependencySynchronize()` at its head. Enabling `launch_pdl=True` (Triton) or the launch attribute alone is a **no-op** without the upstream signal — verified experimentally (single-kernel loop: no gain, reverted).
- **Applies:** Chains of short dependent kernels. sm_90+.
- **Speedup:** Together AI: +Graphs+PDL (incl. fine-grained placement) 895→975 tok/s on H100 Llama-1B decode (98% of a hand-written megakernel).
- **How to apply:** In PTX/Triton inline asm at producer tail: `griddepcontrol.launch_dependents;` ; at consumer head: `griddepcontrol.wait;` ; launch consumer with `cudaLaunchAttributeProgrammaticStreamSerialization`.
- **Sources:** https://agentspulse.github.io/tutorials/megakernel-vs-cuda-graphs/ ; https://github.com/dogacel/auto-gpu-kernel/blob/HEAD/archive/dsa_sparse_attention_h16_ckv512_kpe64_topk2048_ps64/experiments/exp_21/result.md

#### H3. `fence.acq_rel` / scoped atomics instead of `__threadfence()` (cheaper publication)
- **What:** `__threadfence()` lowers to the strongest `.sc` fence. One-way publication (flag protocols, Split-K partials) only needs `fence.acq_rel.gpu` / `cuda::atomic_thread_fence(memory_order_release, thread_scope_device)` + an acquire load — cheaper. PTX 8.6 adds `.sync_restrict` to `fence`/`fence.proxy`.
- **Applies:** Flag-based handoff (Split-K, persistent work queues), producer/consumer. All archs.
- **How to apply:** `asm("fence.acq_rel.gpu;");` after writing the tile, then `st.global.release.gpu` the flag; consumer: `ld.global.acquire.gpu` the flag. Or `cuda::atomic_ref` with `memory_order_release/acquire`.
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§fence, §atom); https://deependujha.github.io/red-arrow/cuda/09-ptx/03-alternate/

#### H4. CUTLASS tile-scheduler knobs — `max_swizzle_size` / `swizzle_size` + `raster_along_m` (actionable form of T46)
- **What:** CUTLASS `PersistentTileSchedulerParams{swizzle_size, raster_along_m}` / `args.scheduler.max_swizzle_size=4` groups tiles so CTAs running concurrently share A-rows/B-cols in L2 (rasterization). `swizzle_size=1` = no swizzle.
- **Applies:** GEMM (persistent kernels, T31). All archs via CUTLASS 3.x/4.x.
- **How to apply:** `params.swizzle_size=4; params.raster_along_m=true; // L2-friendly tile order` in the CUTLASS builder / CuTe DSL `PersistentTileScheduler`.
- **Sources:** https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/utils.html ; https://www.aicassindra.com/blogs/gpu/gpu_cutlass.html

#### H5. `__constant__` broadcast + `prefetchu` (uniform cache)
- **What:** 64 KB `__constant__` memory is broadcast-cached: all lanes reading the *same* address cost ~1 transaction. `prefetchu.L1 [addr];` brings a line into the uniform cache. Use for scalars / small tables / reduction constants shared by a warp.
- **Applies:** Elementwise/reduction kernels with warp-uniform parameters. All archs.
- **Sources:** PTX ISA https://docs.nvidia.com/cuda/parallel-thread-execution/ (§prefetchu); https://www.hackuniversity.dev/cheatsheets/cuda/memory-model

---

## Could not verify / open questions
- **256-bit ld/st on sm_121:** PTX says sm_100+; whether ptxas accepts it for `sm_121`/`sm_121f` was not verified on hardware — test with `ptxas -arch=sm_121a` before using on GB10.
- **`tcgen05.ld.red` on plain sm_100:** PTX 8.8 Table 73 lists sm_101f/103f only; do not assume sm_100.
- **Packed FP8/FP6/FP4 scalar math targets:** PTX 9.4 lists the instructions but per-type Target ISA Notes vary — verify each `.e4m3x4`/`.e2m1x4` form for sm_100f vs sm_121f in the PTX doc before emitting.
- **FA4 numbers** are from the FA4 paper/blog (B200, BF16) — no independent reproduction here; the 10× rescaling reduction is from the FA4 warp-roles skill summary, not the paper text itself.
- **2:4 sparsity on H100** measured *slower* than dense in one lab (cuSPARSELt, BF16, large batch) — treat as shape-dependent, A/B per shape.
- **Fine-grained sync / TMA validity reporting, `applypriority`, TMA `.override::*`, `spcompress`** are sm_107 (Rubin) only — excluded from the actionable list above; do not attempt on sm_90/100/121.
- No live GPU was available in this research session; speedups quoted are as stated by their sources (see Sources), not re-measured.

## Sources
- CUDA C++ Best Practices Guide 13.5 (verified live): https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html
- CUDA Programming Guide §4.6 Fine-Grained Synchronization (verified live): https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/fine-grained-synchronization.html
- CUDA Programming Guide §4.4 Cooperative Groups: https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/04-special-topics/cooperative-groups.html
- PTX ISA 9.5 / 9.4: https://docs.nvidia.com/cuda/parallel-thread-execution/ ; https://docs.nvidia.com/cuda/archive/13.4.1/parallel-thread-execution/index.html
- PTX ISA 8.8 (sm_121, family targets): https://docs.nvidia.com/cuda/archive/12.9.0/parallel-thread-execution/index.html
- Hopper Tuning Guide (DPX): https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html
- CUTLASS Python DSL cpasync: https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/cute_nvgpu_cpasync.html
- CUTLASS utils (tile scheduler): https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/utils.html
- CUTLASS Changelog 4.8/4.9 (tensormap_replace): https://docs.nvidia.com/cutlass/latest/CHANGELOG.html
- CUTLASS primitives (cp_async_bulk_tensor_reduce): https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html
- CUDA Runtime API Execution Control: https://docs.nvidia.com/cuda/archive/13.4.1/cuda-runtime-api/cuda_runtime_api/group__CUDART__EXECUTION.html
- FlashAttention-4 paper: https://arxiv.org/html/2603.05451v1 ; blog: https://www.together.ai/blog/flashattention-4
- FlashAttention-3 paper: https://arxiv.org/html/2407.08608v2/
- FlashDecoding / Split-KV: https://www.llms.blog/posts/flash-decoding-mathematical-foundations-split-kv-parallelism-online-softmax-reduction-and-serving-latency-optimization
- MLA absorption patch: https://huggingface.co/deepseek-ai/DeepSeek-V2-Chat/commit/b6ce8bd086a79c3ea6070bb09f581d7b653dcce2
- DeepGEMM: https://notes.ma7.dev/deepgemm/
- Ozaki scheme: https://arxiv.org/html/2508.00441v3 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7295351/
- 2:4 sparsity: https://www.spheron.network/blog/myth-nvidia-s-2-4-sparsity-doubles-your-inference-throughput/
- CUDA Graphs blog: https://developer.nvidia.com/blog/cuda-graphs
- redux.sync measurement: https://nvidia.github.io/cuda-rust/cuda-oxide/advanced/warp-level-programming.html
- 256-bit ld/st (Triton): https://github.com/triton-lang/triton/pull/9671
- ldmatrix.s8.s4: https://github.com/vllm-project/vllm/issues/49529
- cp.async.bulk.prefetch: https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/async-copy/cp-async-bulk-prefetch
- cp.reduce.async.bulk: https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/async-copy/cp-reduce-async-bulk
- multimem: https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/multimem-ld-reduce-st-red
- st.async: https://ptx.poole.ai/docs/09-instruction-set/10-data-movement-conversion/st-async
- tensormap.replace (Rubin note, pseudo-PTX): https://huangxt.com/wiki/cuda/nvidia-rubin
- tcgen05 absent on sm_120/121: https://gh.evko.io/crucible-notes/ptxas/targets/tcgen05.html
- PDL fine-grained placement: https://agentspulse.github.io/tutorials/megakernel-vs-cuda-graphs/
- Warp-aggregated atomics: https://trentorch.com/cuda/theory/histogram-and-atomics
