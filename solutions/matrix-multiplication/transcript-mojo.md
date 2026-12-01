# matrix-multiplication — Modular Mojo transcript

## Goal

LeetGPU #2 (easy), phase 2, Mojo path: `C(M,K) = A(M,N) @ B(N,K)` fp32 on
the GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API, compiled with
`mojo` from the pip `modular` wheel).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), libNVPTX.so,
`DeviceContext().name()` = "NVIDIA GB10").

## Design

4×4 register tile per thread (16 fp32 accumulators, 8 loads per k step) —
the Mojo analog of the phase-1 CUDA regblock. Full tiles take the
unblocked 16-FMA-per-k path; edge tiles (partial 4×4 at M/K boundaries)
fall back to a scalar bounds-guarded per-element loop, so arbitrary
M/N/K work with one kernel. Grid: 16×16 threads/block, each block covers
64×64 outputs. Host side: LCG payloads, enqueue_create_buffer/copy/
enqueue_function with tuple `grid_dim=(gx, gy)`/`block_dim=(bx, by)`,
host verify per case.

## Development

A chain of Mojo 1.2 language discoveries, each parse-gated:

1. **`comptime` tuple lists aren't runtime-iterable**: `for si in
   range(len(cases))` over a `comptime cases = [...]` fails ("cannot
   materialize ... not ImplicitlyCopyable"); `comptime(...)` inside
   `range(` is a parse error; `@parameter for` is gone. The working form
   is **`comptime for si in range(len(cases)):`** — a compile-time
   unrolled loop — with `comptime m = cases[si][0]` element extraction.
2. **`ref` is a reserved word** in Mojo 1.2 (like `out`): `var ref = 5`
   fails with `unexpected token in expression` at the colon-less
   declaration — the error points at `var`, not the name, so this took a
   bisect (Int/UInt64 annotations parse fine; only the name was broken).
   Renamed to `want`.
3. **Typed float annotations need explicit constructors**:
   `var acc: Float32 = 0.0` is rejected (a float literal won't
   materialize into Float32 in annotation position) — `var acc: Float32
   = Float32(0.0)` parses. Int literals (`var x: Float32 = 3`) coerce
   fine.
4. **2D grid dims are plain tuples**: `IndexList[2](...)` is not in scope
   (needs std.utils import) and `Dim(...)` doesn't exist; the
   `enqueue_function` signature takes `Dim` which a tuple literal
   `(gx, gy)` satisfies. Verified the axis order empirically
   (grid_dim=(4,2): block_idx.x sweeps 0..3, block_idx.y over 0..1 —
   CUDA convention, first tuple element = x).
5. **Numerics of the self-check**: the 4-accumulator kernel vs the
   sequential host sum differs by fp32 accumulation-order noise — abs
   ~1.3e-3 at 256×192×128 (products of magnitude ~100, sums ~±2000),
   which breaks a raw absolute 1e-3 gate. Switched the gate to
   allclose-style scaled error `err / (|want| + 1)` with a 1e-2 guard;
   the final 4×4 kernel actually lands worst 0.0 (exact) on all cases.
6. Kernel evolution at 1024³: naive per-element 1.19 ms (1.80 TFLOPS) →
   2×2 register tile 0.63 ms (3.41 TFLOPS) → 4×4 tile **0.48 ms
   (4.48 TFLOPS)**. 8×8 (64 accumulators) skipped — register spill
   territory (the phase-1 CUDA regblock's smem staging isn't available
   in this pointer-kernel driver path).

## Verification

`python3 harness/test_phase2.py mojo matrix-multiplication` →
```
case  0  m= 2  n= 2  k= 2  ok (worst  0.0 )
case  1  m= 1  n= 3  k= 1  ok (worst  0.0 )
case  2  m= 2  n= 3  k= 1  ok (worst  0.0 )
case  3  m= 5  n= 3  k= 1  ok (worst  0.0 )
case  4  m= 8  n= 6  k= 10  ok (worst  0.0 )
case  5  m= 32  n= 8  k= 16  ok (worst  0.0 )
case  6  m= 256  n= 192  k= 128  ok (worst  0.0 )
matrix-multiplication mojo: all ok
== matrix-multiplication: mojo PASS
```

## Benchmarks (GB10, sm_121; 1024³ fp32, 100-run mean, host clock)

| variant | time | throughput |
|---|---|---|
| 4×4 register tile (final) | 0.480 ms | 4.48 TFLOPS |
| 2×2 register tile | 0.629 ms | 3.41 TFLOPS |
| naive per-element | 1.194 ms | 1.80 TFLOPS |
| CUDA regblock + smem (phase-1) | — | 6.32 TFLOPS (2048³) |

The 4×4 tile closes ~71% of the gap from naive to the CUDA smem-staged
regblock; the remaining gap is the missing shared-memory reuse (each
thread re-loads its A rows and B columns from L2/L1).

## Teaching pass

- `comptime for` is Mojo 1.2's replacement for both `@parameter for` and
  runtime iteration over comptime containers — the unrolled loop is the
  only way to walk a comptime list and materialize its elements.
- Reserved words now include `ref` (alongside `out` from the gate) — the
  parse error lands on `var`, never on the word itself; when an innocent
  declaration "can't parse", rename the variable first.
- Float-typed `var` annotations reject bare literals but accept
  constructor calls — write `var x: Float32 = Float32(0.0)`.
- `grid_dim`/`block_dim` take tuple literals with CUDA axis order (x
  first); no IndexList import needed.
- Register tiling transfers to Mojo unchanged: 4×4 accumulators buy
  2.5× over naive exactly like the CUDA ladder predicts (M09).

## Rewrite of the GB10 CUDA kernel: solution_sm121.mojo (2026-12-01)

Steer: "Rewrite this gb10 kernel in mojo with the arch suffix in the
name" — the 27.49 ms / 15.0 TFLOPS FFMA kernel (solution_sm121.cu) as a
per-arch Mojo file, then benchmark vs the CUDA kernel and cuBLAS.

**What carries over.** The FFMA consume shape is fully expressible: 8x8
register micro-tile per thread (64 fp32 accumulators, as 8 rows of
SIMD[DType.float32, 8]), 16x16 threads per 128x128 block, rows on grid
Y, whole-K loop, 64 FMA per k step. The B dimension is vectorized the
way the CUDA kernel's round-4 LDS.128 is: one 32-byte SIMD B load per k
step (col0 = tx·8 keeps B/C accesses 32B-aligned when K%8==0; the edge
path falls back to the generic file's scalar bounds-guarded loop).

**What the Mojo 1.2 driver path cannot express** (repo-wide established:
phase2-conventions memory, simple-inference/softmax/gelu transcripts):
no shared memory → no 3-stage cp.async pipeline, no XOR-swizzled/padded
smem tiles; no atomics → the T55 picker's split-K branch can't port;
no barriers → no block-level pipelining. These are not omitted by
choice — the file documents each in place.

**Mojo 1.2 language notes** (parse-gated, on top of the generic file's
list): `InlineArray` is not importable in this toolchain (probed
std.inline_array / collections / memory paths — none resolve; scalars
or SIMD vectors are the only register arrays); `SIMD[DType.float32, 8]`
requires the `DType.float32` parameter form (`SIMD[Float32, 8]` is a
type error); `Pointer.load[8]()` works but is deprecated in favor of
`unsafe_load[8]()`; `perf_counter_ns` from `std.time` is the wall
clock; device-buffer fills need per-shape HOST buffers (`enqueue_copy`
has no src/dst offset — a bigger device buffer cannot be filled from a
smaller host one; "not enough data in src" at runtime).

**The bug I re-made:** first version indexed A with the output-width
stride (`a[(row0+t)*K + i]`) instead of the contraction stride
(`a[(row0+t)*N + i]`) — caught by the self-check at case 5 (32,8,16),
exactly the transpose-convention trap (C(M,K) = A(M,N)·B(N,K): A's row
stride is N, B's is K). Case 5 passed only after the fix; all 10
self-check cases + a 512^3 host-verified case in the bench then green.

**Benchmarks** (GB10, 5-rep best, same session as the CUDA/cuBLAS sweep;
flock-serialized):

| shape | Mojo (this file) | CUDA FFMA (solution_sm121.cu) | cuBLAS SGEMM | Mojo/CUDA |
|---|---|---|---|---|
| 1024³ | 0.450 ms / 4.77 TF | 0.287 ms / 7.49 TF | 0.138 ms / 15.51 TF | 0.64x |
| 2048³ | 2.88 ms / 5.96 TF | 1.256 ms / 13.68 TF | 1.020 ms / 16.84 TF | 0.44x |
| 4096³ | 24.97 ms / 5.51 TF | 9.00 ms / 15.28 TF | 7.36 ms / 18.67 TF | 0.36x |
| 8192×6144×4096 | **74.62 ms / 5.53 TF** | **27.49 ms / 15.0 TF** | **28.70 ms / 14.36 TF** | 0.37x |
| 8192³ | 198.6 ms / 5.54 TF | 82.7 ms / 13.29 TF | 62.8 ms / 17.50 TF | 0.42x |

(vs the generic 4x4 scalar Mojo file: 4.48 TF @ 1024^3 → this file 4.77 TF,
+6.5% from the 8x8 SIMD tile + 32B B loads.)

**The reading.** Mojo lands on a ~5.5 TFLOPS plateau at large shapes —
2.7x behind our CUDA kernel, 2.6x behind cuBLAS, at 14% of the FFMA
roofline. That plateau IS the missing smem stage: without it every block
re-streams its full A and B slabs through the cache hierarchy every k
step (≈6.4 GB each on the perf shape) and the per-thread load chain
(8 A broadcasts + 1 B vector) has nothing to hide latency behind. The
CUDA kernel's 3-stage cp.async pipeline is precisely the piece the
driver path cannot express. The small-shape gap is smaller (0.64x at
1024³) because tiling overhead dominates there, not staging.

**Conclusion:** the arch-suffixed Mojo file exists and passes, but the
CUDA file remains the GB10 solution of record — the 2.7x gap is a
toolchain-expressiveness limit, not a tuning gap. If a future Mojo adds
smem/barriers/atomics to the driver path, the file's header already
names the three pieces to add.

## Round 2: shared-memory staging — the record corrected (2026-12-01)

Steer: "do all this research and make sure that the Mojo kernel is as
efficient," with live-toolchain evidence that round 1's "no shared memory /
no barriers" conclusion was wrong. Verified independently before building:
`stack_allocation[..., address_space=AddressSpace.SHARED]` from std.memory
allocates real shared memory (68 KB confirmed on GB10; the opt-in above the
48 KB launch default is automatic), `barrier()` from max.gpu is a full-block
sync (256-thread write/read-back probe exact), and vectorized smem access
works (`unsafe_store[8]`/`unsafe_load[8]`). Round 1's probes had used Mojo
24.x-era import spellings (`gpu`/`memory` modules) and misread the import
errors as missing features. Device float atomics remain genuinely absent
(Pointer has no atomic_add; std.atomic.Atomic wraps a value host-side) —
the split-K branch still cannot port.

**The staged kernel** (solution_sm121_staged.mojo): 2 buffers of
[A 128x32 | B 32x136] = 66 KB, 16x16 threads on 128x128 tiles, per k-block
two-phase staging (all global loads issue into LOCAL register arrays first,
then smem stores drain them), barrier, the full 8x8-register consume
(8 A broadcasts + one 8-wide B vector, 64 FMA per k-step), and the
last-k-block in-loop store. CORRECT: all 10 self-check cases + 512^3
host-verified, worst scaled error 0.0.

**Measured: 2303 ms / 0.18 TFLOPS on the perf shape — 31x slower than the
no-smem kernel (74.6 ms / 5.5 TF).** Not shipped as the solution; kept as a
documented experiment.

**The investigation** (this is the valuable part — a toolchain cliff,
documented for the next attempt):

- A first pipeline (stage kb+1 into a second buffer before consuming kb,
  register-prefetch form, 2 barriers per k-block) was built and passed all
  correctness cases, then measured 40x slower than the no-smem kernel.
- 20+ controlled variants failed to recover it: removing the XOR swizzle
  (unswizzled staging+consume), removing the LOCAL register arrays (direct
  load→store staging), removing the value-shuffle chains (the PTX had shown
  a 128-byte __local_depot with st.local/ld.local on the av0→av1→av2→av3
  rotation — real, but fixing it changed nothing), single vs double vs
  triple buffering (66 KB vs 99 KB), BK=32 vs BK=16 (occupancy 1 vs 2
  blocks/SM), declaration order, barrier count (1 vs 2 per k-block), guard
  removal, store placement (post-loop vs in-loop vs last-iteration-only).
- Every piece is individually fast at this exact shape: staging-only kernel
  57.7 ms (it moves the same 12.8 GB the full kernel moves); honest barrier
  probe 24 ns per round at 48 blocks × 256 threads; acc-across-barrier and
  divergent-if probes sub-millisecond.
- PTX comparison: the staged kernel compiles to 143 registers, 0 spill
  bytes, 0 local traffic — the 40x is not spilling, not occupancy (regs
  and smem both allow the same 1 block/SM as the CUDA kernel), not barriers,
  not address math (the xor.b64 chains were removed with no effect).
- THE SMOKING GUN: a layout-mismatched twin of the same kernel (consume
  reading a different element mapping — semantically wrong, identical
  instruction mix and addressing pattern) runs **5.4 TFLOPS** through the
  same benchmark harness. Semantically-identical-instruction sequences land
  on either side of a 30x cliff depending on details as small as
  declaration order; PTX-level inspection shows no spills or local memory
  on either side. This is a ptxas-scheduling/codegen pathology in the
  Mojo→PTX→SASS path for this kernel shape, not a memory-system limit and
  not an expressiveness limit.
- For calibration, the CUDA kernel with the same structure (8 warps, smem
  staging, __syncthreads per stage, same tile geometry) runs 15 TFLOPS via
  nvcc+ptxas on the same GPU.

**Bottom line:** the steer's premise is confirmed — Mojo 1.2 CAN express
the staged design, and the staged kernel is correct. "As efficient as the
CUDA kernel" is currently blocked by a Mojo/NVPTX codegen cliff on this
specific structure (correct variant 0.18 TF vs CUDA 15 TF vs no-smem Mojo
5.5 TF), not by missing toolchain features. If a future Mojo fixes the
scheduling, solution_sm121_staged.mojo is the ready-made starting point;
the file header names everything already tried.

## Round 3: atomics correction + line-by-line translation (2026-12-01)

**Atomics: the round-2 "no atomics" claim was WRONG too.** Device atomics
exist in Mojo 1.2.0 as STATIC methods on std.atomic.Atomic:
`Atomic.fetch_add(ptr, value)` and
`Atomic.fetch_add[ordering=.RELAXED](ptr, Float32(...))` (UPPERCASE members
on 1.2 — the 1.3 nightly renames to lowercase; do not mix). Verified live
on the GB10: 256 threads → int32 = 256, float32 relaxed = 256.0, exact.
The modular repo's own kernels use it (pmpp chapter_09 fig9_15 histogram,
nn/gather_scatter's _atomic_add wrapper — which notes relaxed avoids a
device-scope fence per update). Inlined PTX (`red.global.add.f32` via
inlined_assembly) also works but is the fallback. The correct capability
list is now: smem YES, barriers YES, vec4 YES, async_copy API YES, atomics
YES via std.atomic.Atomic.fetch_add.

**The line-by-line translation** (solution_sm121_ffma.mojo, in /tmp during
verification): mm_ffma_kernel ported feature-for-feature — same BM/BN/BK/
stages/stride constants, same XOR swizzle and padded-B index math, same
8x8 FFMA consume, same epilogue with the zero-column rule and
Atomic.fetch_add[.RELAXED] wired into all three store paths, 99.0 KB smem
(verified: the full-size declaration, launch, far-end write/read all exact
— the pipeline size itself launches fine). Compiles clean.

**It HANGS at the first kernel enqueue** (case 2x2x2, nblk=1, one block):
"case 0 starting" prints, the enqueue never returns, host sits at ~0% CPU
(idle wait, not compute), kill leaves zombie processes. Nine structural
bisects each pass in isolation: 99KB smem + two-phase staging (1024.0
exact), while+barrier loop, all-threads-skip consume, the dead SIMD
consume body, the real guarded staging math with swizzle, kernel-scope acc
decls + in-loop prefetch, the epilogue block, the two-stage prologue loop,
and Atomic.fetch_add call sites — all green. Two real bugs found and fixed
along the way (a missing a6 XOR-swizzle in the consume; probe-side stale
expectations), neither is the hang. Like the round-2 30x cliff, this is a
codegen/driver pathology specific to the FULL kernel — semantically-
complete pieces assemble fine, the assembled whole does not run.

**async_copy (cp.async): API EXISTS, device-side call BLOCKED by typing.**
`max.gpu.memory.{async_copy, async_copy_commit_group, async_copy_wait_group}`
compile; `async_copy` requires `src` typed
`Pointer[..., address_space=AddressSpace.GLOBAL]`, and `enqueue_function`
cannot encode a DeviceBuffer as a GLOBAL-space parameter (constraint
failure: "argument #1 of type 'DeviceBuffer[float32]' is not encodable as
the declared function argument type 'Pointer[..., GLOBAL]'"). In-kernel
retag attempts (bitcast — produces pointer-to-pointer; Int roundtrip — no
Int ctor; UnsafePointer param — same enqueue constraint) all fail. The
translation therefore stages synchronously with the IDENTICAL 3-stage
buffer rotation and index math; the async_copy swap-in is mechanical once
a GLOBAL-typed pointer can reach the kernel.

**What ships:** solution_sm121.mojo (no-smem, 74.6 ms / 5.5 TF) remains
the solution of record; the CUDA solution_sm121.cu (27.5 ms) remains the
fastest implementation. The translation file is preserved in /tmp/mmwork/
solution_sm121_ffma.mojo with this analysis; it does not ship until the
hang is understood.
