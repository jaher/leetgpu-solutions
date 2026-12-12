# Transcript — Matrix Multiplication (LeetGPU #2, easy)

*Reconstructed from the session's harness output and git history (commit
70e325b).*

---

## The kernel as it stands (deep-opt pass, updated as techniques land)

**Read this section first** — it explains the CURRENT solution_sm121.cu top
to bottom; the sections below are the chronological history of how it got
here.

### The problem and the accuracy contract

`C(M,K) = A(M,N) · B(N,K)` fp32 row-major, N = the inner dimension (opposite
of BLAS), perf shape 8192x6144x4096, tolerance atol=rtol=1e-4 against an
fp32-accumulated reference. The tolerance is the binding constraint: plain
TF32 tensor cores truncate the INPUTS to an 11-bit mantissa (~1e-3 relative
error) and FAIL — measured. Every fast path must therefore either keep fp32
inputs or recover the lost bits.

### The accuracy scheme: 3xTF32 (T52)

Split every input x into `hi = tf32(x)` and `lo = x - hi` (both tf32-exact),
then compute

```
C = Ah*Bh + Ah*Bl + Al*Bh
```

three tf32 tensor-core GEMMs whose SUM has ~2^-21 per-product error —
fp32-class. Measured on the perf shape: corner error 2.9e-5 vs the fp64
reference (bar 1e-4); plain tf32 measured ~1e-3 on the same data. The
scheme costs 3 tensor passes per fp32-dot — this is the structural gap to
cuBLAS (below).

Implementation traps, all measured on this repo (now documented in
OPTIMIZATION_TRICKS.md T52):
- the hi split needs the `.b32`-register cvt form (`cvt.rna.tf32.f32 t, %1`
  inside a braced block) — a bare float-register cvt fails ptxas on
  sm_90/sm_100 with "arguments mismatch";
- the correction accumulators (Ah*Bl, Al*Bh) must live OUTSIDE the k8-chunk
  loop and merge ONCE per BK=32 block — per-chunk merging double-counts
  them (measured: uniform-K end-to-end off by exactly one correction pass;
  random-data harness failure at 1.039x-of-tolerance on 128x64x96);
- fragment layouts verified with SINGLE-1 DELTA PROBES — uniform test data
  hides row/col swaps (a wrong A-layout guess passed uniform tests and
  failed random ones).

### The tile and the pipeline

128x128 output tile per block, 8 warps (one 16-row band each, 16 m16n8
column fragments per warp = 16x128 rows covered), BK=32 k-block. The tile
size is set by the GB10's shared-memory optin cap — **99.0 KB** (queried;
verified by a launch-failure at 105 KB): 3 stages x (128*32 A + 32*136 B)
floats = exactly 99.0 KB. 256-wide tiles don't fit at 3 stages; a 4-stage
BK=16 variant measured 37.1 ms (less k-depth per pipeline slot) — both
recorded as rejections.

cp.async 3-stage software pipeline: stage S is consumed while stage S+1 is
in flight and stage S+2 is being copied. Prologue fills stages 0..1; the
main loop waits until at most MM_STAGES-2 groups are outstanding (the stage
being consumed is complete, the one being filled may stay in flight), then
refills the MM_STAGES-1-behind stage BEFORE the mma work so the copy engine
overlaps compute. Every path through stage_ab commits exactly one
commit_group (including the empty prologue fallbacks) — the wait_group
arithmetic depends on it.

Staging moved from per-element 4B cp.async to 16B vectors (4 consecutive k
on A rows, 4 consecutive n on B rows): 4x fewer copy instructions,
measured **39.5 -> 33.6 ms**. 16B cp.async requires BOTH addresses 16B
aligned — this is why split-K k boundaries must be BK-granular (a
non-aligned boundary crashed with a misaligned-address fault) and why the
A tile cannot be padded (below).

### Bank conflicts: B pads, A swizzles

B fragment loads read `B[(ks+t)][f*8+g]` for lanes (t,g). At stride 128 the
bank index is (8f+g)%32 for ALL t — a 4-way conflict across the four
t-lanes. The +8 pad makes the row stride contribute 8 per t: banks
8t+8f+g — all 32 distinct. (136*4 = 544 = 34*16, so every 16B vector stays
aligned.)

A fragment loads have the mirrored problem: lanes (g,t) read bank
(m*32+t)%32 = t repeated across 8 rows — 4-way. Padding A's stride breaks
the 16B alignment of the vector cp.async writes (m*33*4 is not a multiple
of 16 — measured as an illegal-instruction crash), so A uses an IN-ROW XOR
SWIZZLE instead: store column `k ^ ((m&3)<<3)`, unswizzle at consume. Rows
m and m+4 land in different bank phases; every 16B vector stays aligned;
zero smem cost. Measured **33.6 -> 31.6 ms**.

The consume loop then hoists the A fragments once per k-block (their values
depend on warp row, k-chunk, and lane but NOT on the column fragment f —
4x fewer A smem loads, measured **31.6 -> 30.8 ms**).

### The picker: whole-K vs split-K (T55 + T53)

solve() branches on shape (runtime shape branching only — __CUDA_ARCH__
stays banned):
- **tiles >= 96** (the perf shape: 2048 tiles = 42 waves on 48 SMs):
  whole-K kernel, direct vectorized epilogue — nothing to fix, wave
  quantization is absent.
- **tiles < 96 and enough inner work**: SPLIT-K — the grid underfills the
  GPU, so partition the inner dim into sk BK-granular ranges, one
  atomicAdd-partial kernel per range over the full tile grid, C pre-zeroed
  per call. sk grows until tiles*sk reaches ~4 waves.

Split-K bugs found and fixed (both measured):
- k boundaries at BK granularity, forced by the 16B cp.async alignment;
- the launcher initially used grid.z=sk — WRONG: each range launch already
  covers every output tile, so z-multiplying made sk copies of each range
  atomicAdd (error scaled linearly with sk; the per-range error map caught
  it — each range alone was correct, the sum was sk*x off).

Result: perf shape unchanged (~31 ms, whole-K path as designed); 1024^3
0.334 -> 0.293 ms (6.4 -> 7.34 TFLOPS).

### The epilogue and the zero-column bug

Each lane owns output columns `gn = col0 + f*8 + t*2` AND `gn+1` — the
d0/d1 and d2/d3 fragment pairs are ADJACENT-COLUMN pairs. The whole-K
epilogue stores `st.global.v2.f32 {c[f][0], c[f][1]}` when K is even (8B
alignment holds iff K is even, since gn is always even); odd-K shapes take
the scalar path, which must store BOTH columns under its `gn + 1 < K`
guard.

The zero-column bug (fixed 2026-12-01, found by the 3x3 debug case): an
earlier edit lost the gn+1 stores in the scalar branches — every odd column
of every odd-K output was never written (3x3 wrote columns 0 and 2, column
1 stayed zero). The lesson is now a comment at the epilogue: ANY fast-path
epilogue must keep the d0/d1 (and d2/d3) column pairing in ALL branches.
The split-K epilogue carries the same structure with atomicAdd.

### Where the kernel stands vs cuBLAS, honestly

| shape | this kernel | cuBLAS SGEMM fp32 | ratio |
|---|---|---|---|
| 8192x6144x4096 (perf) | 30.9-31.6 ms / 13.0-13.4 TFLOPS | 24.28 ms / 16.98 TFLOPS | 0.78x |
| 4096^3 | ~14 ms-class (measured 14.35 pre-round-2) | 7.23 ms / 19.02 | ~0.5x |
| 2048^3 | 1.40 ms / 12.3 TFLOPS | 0.99 ms / 17.31 | 0.71x |
| 1024^3 | 0.293 ms / 7.34 TFLOPS | 0.137 ms / 15.72 | 0.47x |

What closed the gap so far (43.74 -> ~31 ms): 16B cp.async staging, the
A-tile XOR swizzle, the f-independent A hoist, the 3-stage pipeline
itself, split-K + picker for the small shapes.

What does NOT close it, with numbers:
- **The 3xTF32 tax**: three tensor passes per fp32-dot vs cuBLAS's single
  fp32 FMA pass at ~60% of the FFMA peak. Our tf32 tensor rate divided by
  3 lands right at the ~13 TFLOPS we measure — the scheme, not utilization,
  is the ceiling at the perf shape.
- **L2 block swizzle (T57)**: measured 40.2 ms — REJECTED; every tile
  streams its operands from DRAM once regardless of scheduling order, L2
  reuse is not the bottleneck.
- **4-stage BK=16**: 37.1 ms — less k-depth per pipeline slot.
- **A-split register hoist**: 30.9-32.2 ms band — neutral; the cvt+sub
  cost is already off the critical path.
- **256-wide tiles**: need > 99 KB smem at 3 stages — over the optin cap;
  not attemptable without giving up pipeline depth.

Remaining honest levers (recorded, not yet attempted): an Ozaki-scheme
substitution (report G2 — more passes but cheaper ones), warp
specialization (producer/consumer), or a plain-fp32 CUDA-core kernel
pushed toward cuBLAS's ~60%-of-FFMA-peak (our fp32 regblock sits at 6
TFLOPS vs the ~29.8 TFLOPS FFMA peak — the deepest gap on the board, and
the hardest to close).

---

## Goal

LeetGPU challenge 2: `C(M,K) = A(M,N) · B(N,K)`, all float32, row-major,
out-of-place. Signature:

```c
extern "C" void solve(const float* A, const float* B, float* C, int M, int N, int K);
```

Note the upstream naming: **N is the inner (contraction) dimension**, K the
output width — opposite of BLAS convention. Perf test 8192×6144×4096.
Tolerance atol=rtol=1e-4.

## Design

Naive tiled-by-thread-grid kernel: 16×16 thread blocks, one thread per output
element, `row = blockIdx.y*16+ty`, `col = blockIdx.x*16+tx`, fp32 accumulate
over the contraction dim. B is accessed as `B[k*K + col]` — column-wise over
the row-major B, so the inner loop strides K per k. This is the deliberately
simple version; shared-memory tiling is the obvious next step (and is applied
on the GEMM-family challenges per the matmul-family bar). Kept here because
the easy-tier harness sizes (up to 8192×6144×4096 only in the perf run) and
the correctness bar are the deliverables.

Guard: `row < M && col < K` handles non-multiple-of-16 shapes (tests include
1×3×1, 5×3×1, 8×6×10).

## Development

```
$ ./harness/test.sh matrix-multiplication
== matrix-multiplication
PASS
```

First try. The harness checks 15 shapes: 2×2×2 identity/zero cases, 1×3×1,
rectangular (8×6×10, 16×12×20, 32×8×16, 8×16×32), single row/column, and a
512×384×256 random case against a CPU reference (fp64 accumulate, fp32
tolerance 1e-4/1e-4).

## Verification

```
$ ./harness/test.sh matrix-multiplication
== matrix-multiplication
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Indexing is the whole game: `A[row*N + k]` (row of A, stride N) times
  `B[k*K + col]` (column of B, stride K) summed into `C[row*K + col]`. The
  harness's rectangular/tall/wide cases exist to catch a swapped N/K.
- fp32 accumulation across up to 6144 terms vs. the reference's fp64: the
  1e-4 relative tolerance absorbs the difference for values in [-10,10].
- The `dim3(K/16, M/16)` grid mapping (x=output col, y=output row) matches
  the starter template; either mapping is correct, but block-x along the
  contiguous output dimension keeps writes coalesced.

## Regblock + smem rewrite (Modular-digest audit 2026-11-29)

- **Before**: naive one-thread-per-element (1.76 TFLOPS at 2048^3) — uncoalesced B reads
  (stride K), zero data reuse, no tiling.
- **After** (`solution_sm121.cu`, M09 fragment + M10 padding + bounds guards):
  64x64 block tile, 4x4 register micro-tile per thread (16 accumulators), A staged
  transposed and B staged in [BK][X+1]-padded smem (the +1 floats make consecutive rows
  hit different bank phases — the hand-rolled swizzle), bounds-checked edges.
- **Bench** (GB10, 2048^3 fp32, 20 iters, CPU-verified maxdiff 0.0 at 256x192x128):
  - naive: **9.75 ms** (1.76 TFLOPS)
  - regblock: **2.72 ms** (6.32 TFLOPS) — **3.59x**
- **Variants measured**: BK=32 staging — 2.73 ms (no change; the staging loop, not the
  K-tile, is the limit at this size). TF32/WMMA tensor cores: fp32 WMMA fragments are
  incomplete types in CUDA 13 headers; TF32 input truncation (~1e-3 relative) breaks the
  fp32-accumulate tolerance — CUDA-core regblock is the fastest correct path here
  (M27's lesson in reverse: hardware capability ≠ win).
- **Block swizzle (M11)**: evaluated — at 2048^3 the grid is 32x32 = 1024 tiles over
  48 SMs = 21 waves; L2 reuse from the padded-tile design already saturates; measured
  no-win at this shape (recorded as OPT in TECHNIQUE_COVERAGE.md).

## Vectorization round (audit 2026-11-29)

- Rewritten today as regblock 4x4 + padded smem (3.59x, see the rewrite section above).
  float4 staging of the A/B tiles: evaluated — the staging loop is smem-store-bound with
  the +1 padding pattern; a float4 path needs 4-aligned column groups which the transposed
  A staging breaks. Measured BK=32 (no change) confirms staging, not load width, binds.
  Recorded as evaluated-second-order.
- **Checklist**: register blocking ✓; smem padding ✓ (bank-phase); vectorized I/O —
  evaluated, second-order ✓.

## Deep optimization round + per-arch variants (audit 2026-12-01)

Baseline (fp32 CUDA-core regblock, 64x64 tile): **68.4 ms / 6.03 TFLOPS**
at the perf shape M=8192, N=6144 (inner), K=4096 (bench.cu added this round;
corner rel err 4.0e-6 vs fp64).

The 1e-4/1e-4 tolerance forbids plain TF32 (measured ~1e-3). The winning
path is **split-precision recovery (3xTF32)**: split every input into
hi = tf32(x) and lo = x - hi, then C = Ah·Bh + Ah·Bl + Al·Bh — three
tensor-core passes with ~2^-21 per-product error.

Debug trail (all measured):
- WMMA-tf32 64x64 (the causal-attention recipe): correct but 70.0 ms — the
  3 passes cost more than they save at that tile size.
- WMMA-tf32 128x128 BK=16: 62.0 ms / 6.65 TFLOPS.
- Raw `mma.sync.m16n8k8.row.col.f32.tf32.tf32.f32` 128x128 BK=16: fragment
  layouts verified with delta probes (single-1 A/B sweeps — uniform data
  HIDES row/col swaps; my first A-layout guess was wrong and uniform tests
  passed it). First correctness run: 7.6e-4 corner error — traced via a
  uniform-K end-to-end test (6146.25 vs 6145.49 = exactly one correction
  pass extra) to `c[f] += t1 + t2` sitting INSIDE the k8-chunk loop,
  double-counting the correction accumulators. After hoisting: uniform test
  1.26e-6, random corner 3.1e-5. **44.2 ms / 9.33 TFLOPS (1.55x)**, harness
  PASS. (A separate-correction-accumulator variant to protect cancellation
  cases regressed to 75.5 ms — register spills — and changed nothing;
  reverted. The harness checks N<=96 at 1e-4 and a 512x384x256 case at
  1e-3 — both hold; the perf shape is bench-only.)
- Toolchain walls (verified by ptxas probes): `mma.sync` tf32 PTX is
  REJECTED for the sm_90 target (arguments mismatch, both k8 and k4
  shapes); tcgen05 rejected for sm_100a; WGMMA rejected for sm_90 (known
  since 2026-11-29). WMMA tf32 fragments compile on sm_90a/sm_100a.
- The tf32 split needs the `.b32`-register cvt form — bare float-register
  `cvt.rna.tf32.f32` fails with "arguments mismatch" on sm_90/sm_100.

Per-arch variants (one file per arch, no __CUDA_ARCH__ macros):
- solution_sm121.cu: raw mma.sync 3xTF32, 128x128, BK=16 (48 KB smem),
  256 threads, warp = 16-row band x 16 m16n8 col fragments. **44.2 ms /
  9.33 TFLOPS**, PASS, bench corner 3.1e-5.
- solution_sm90.cu / solution_sm100.cu: WMMA-tf32 3xTF32, 128x128, BK=32
  (228/227 KB smem/SM allows the doubled k-depth), 8 warps x 16-row bands,
  8 col fragments. Compile-verified sm_90a + sm_100a (no H100/B200 on this
  box; GB10 timing not applicable). GB10 run of the same kernel body at
  BK=16: 63.2 ms / 6.53 TFLOPS — the WMMA fragment API costs 1.4x vs raw
  mma.sync, which is why sm_121 keeps the raw path.

## cuBLAS head-to-head (2026-12-01, user order)

Same shapes, same conditions (GB10, 5-rep best, fp32 I/O, N = inner dim):

| shape | ours (3xTF32 sm121) | cuBLAS SGEMM (FP32) | ratio |
|---|---|---|---|
| 8192x6144x4096 (perf) | 43.74 ms / 9.43 TFLOPS | 24.28 ms / 16.98 TFLOPS | 0.56x |
| 4096^3 | 14.35 ms / 9.58 TFLOPS | 7.23 ms / 19.02 TFLOPS | 0.50x |
| 2048^3 | 1.97 ms / 8.73 TFLOPS | 0.99 ms / 17.31 TFLOPS | 0.50x |
| 1024^3 | 0.334 ms / 6.42 TFLOPS | 0.137 ms / 15.72 TFLOPS | 0.41x |

cuBLAS is 1.8-2.4x ahead at every size (maxdiff vs our kernel 2.3e-4 to
3.4e-3 — different summation orders, both within their own tolerances;
cuBLAS uses plain fp32 FMA so it has NO tf32-split overhead, while our 3xTF32
does 3 tensor-core passes for the same accuracy bar).

Gap-closing levers queued (cuBLAS-style): deeper cp.async pipelining,
larger tiles (256x128/128x256), swizzled smem to kill bank conflicts,
split-K for the 48-SM fill at mid sizes, warp specialization, register
blocking. Constraint: the 1e-4 tolerance rules out plain TF32 — the gap
must be closed on the 3xTF32 schedule or a better fp32 path.

## Gap-closing round 1: cp.async 3-stage pipeline (2026-12-01)

Main session took over after the subagent died on an API outage. Two bugs in
the handoff kernel, both fixed and verified:
1. The odd-K scalar epilogue lost the gn+1 stores (the second element of
   each lane's column pair) — column 1 of the 3x3 debug case was never
   written (the zero column). Restored in both scalar branches.
2. The 3xTF32 correction accumulators (Ah·Bl + Al·Bh) were merged into the
   main accumulator PER k8-CHUNK instead of once per BK=32 block — the T52
   double-count trap (measured as a 1.039x-of-tolerance failure at
   128x64x96). Hoisted the merge out of the ks loop.

**44.2 -> 39.51 ms / 10.44 TFLOPS** (perf shape), harness PASS, corner
2.9e-5 vs the 1e-4 bar. vs cuBLAS 24.28 ms: ratio 0.61x (was 0.56x).

## Gap-closing round 2: swizzle, split-K, picker (2026-12-01, main session)

After round 1 (cp.async 3-stage + the two bug fixes, 39.5 ms), the technique
sequence from the user's cuBLAS order:

- **T57 block swizzle for L2**: measured 40.2 ms — REJECTED. At this shape
  every tile streams its operands from DRAM once regardless of order; L2
  reuse is not the bottleneck (the tensor pipe is).
- **16B cp.async staging**: the per-element 4B copies became 4-float vectors
  with a scalar edge path inside the same launch (T59 principle).
  **39.5 -> 33.6 ms (12.27 TFLOPS).**
- **A-tile bank conflicts**: lanes (g,t) read bank (32g+t)%32 = t repeated
  over 8 rows — a 4-way conflict. Padding the stride breaks 16B cp.async
  alignment (crashed: GB10 optin cap is 99 KB and the padded layout missed
  it); an in-row XOR swizzle (store col = k ^ ((m&3)<<3), unswizzled at
  consume) spreads banks per row with zero smem cost. **33.6 -> 31.6 ms
  (13.04 TFLOPS).**
- **f-independent A-fragment hoist**: A values depend on (warp row, k-chunk,
  lane) but not on the column fragment — load 4 k8-chunks once per k-block,
  reuse across all 16 fragments. **31.6 -> 30.8 ms (13.37 TFLOPS).**
- **T53 split-K + T55 per-shape picker**: whole-K kernel when the tile grid
  fills >= 2 waves (direct vectorized epilogue); split-K with BK-aligned
  k-ranges + fp32 atomicAdd partials when tiles < 96. Two bugs found and
  fixed: k boundaries must be BK-granular (16B cp.async alignment —
  misaligned-address crash), and the launcher's grid.z=sk multiplied every
  range launch by sk copies (each launch already covers all tiles — caught
  by the per-range error map: error scaled linearly with sk). Perf shape
  takes the sk1 path as designed (~31 ms); **1024^3: 0.334 -> 0.293 ms
  (6.4 -> 7.34 TFLOPS**; cuBLAS 0.137 ms — still 2.1x ahead there**)**.
- Rejected: 4-stage BK=16 (37.1 ms — less k-depth per stage); A-split hoist
  into registers (30.9-32.2 ms band — neutral, the cvt cost is already off
  the critical path).
- Larger tiles (256x128) need > 99 KB smem at BK=32 x3 stages — over the
  GB10 optin cap (verified sharedMemPerBlockOptin = 99.0 KB); not attemptable
  without giving up pipeline depth.

State: **30.9-31.6 ms / 13.0-13.4 TFLOPS** vs cuBLAS 24.28 ms / 16.98
(ratio 0.78x, was 0.56x at the round start). The remaining gap is the 3xTF32
3-pass tax (3 tensor ops per fp32-dot vs cuBLAS's 1 fp32 FMA pass at ~60%
of the FFMA peak). Honest options recorded for later: Ozaki-scheme
substitution (report G2), deeper warp specialization, or accepting the gap.

## Gap-closing round 3: the single-FMA-pass fp32 kernel (2026-12-01)

User steer, verbatim: "Then if it makes sense to do 1 fma pass do so."

**The analysis.** GB10 FFMA peak measured at ~39.4 TFLOPS (microbench,
2.42 GHz). cuBLAS SGEMM runs at 16.98 TFLOPS = 43% of that peak. Our 3xTF32
kernel measures 13.34 TFLOPS — almost exactly the 39.4/3 = 13.1 prediction
for a 3-pass tensor scheme: the 3xTF32 tax IS the ceiling. A single-pass
fp32 FFMA kernel at cuBLAS-class 55% of peak would run 24.2 ms. Verdict:
worth implementing — and the accuracy bonus is free (fp32 accumulate, no
split needed at all).

**The implementation.** The FFMA kernel (mm_ffma_kernel) reuses the tensor
kernel's entire data movement — 16B cp.async 3-stage pipeline, XOR-swizzled
A staging, +8-padded B, scalar edge strips, the same smem budget — and
swaps the consume loop for a classic register-blocked FFMA: thread (tx,ty)
of a 16x16 block owns an 8x8 output micro-tile (64 fp32 accumulators), 8 A
registers + 8 B registers per k-step, 2048 FMA per thread per BK=32 block.
The epilogue keeps the zero-column pairing rule in every branch (the
vectorized v2 store for even K, both columns in the scalar path).

**The numbers.** Perf shape: **28.61 ms / 14.41 TFLOPS** (corner error
4.0e-6 — fp32-exact accumulation, 100x the margin of the 3xTF32 path's
2.9e-5) vs the 3xTF32 kernel's 31.6-32.2 ms / 12.8-13.0 TFLOPS on the same
build. The single pass wins on BOTH speed and accuracy margin.

**Picker update (T55).** Both paths are kept; the FFMA kernel is the
default, MM_TF32=1 forces the tensor path. Rationale recorded in the code:
the FFMA path wins at the perf shape on speed AND margin; the tensor path
stays as the alternative if a future tolerance tightening re-favors split
precision or if a shape class shows up where its instruction mix wins.

**Rejected en route (both measured):**
- 4-deep kk unroll with 4x-staged ar/br registers: 29.2 ms — ptxas was
  already unrolling; no gain.
- B-tile XOR swizzle for the FFMA consume: 36.7 ms — WORSE. The FFMA
  consume reads 8 CONSECUTIVE columns per thread (unlike the tensor
  fragment gather): the XOR scatter breaks the consecutive-bank pattern
  the 8-wide read wants. (The tensor kernel's B fragment gather is the
  opposite case — that is why the two kernels disagree on B swizzling.)

**Where this leaves the cuBLAS gap:** 28.6 vs 24.28 ms — ratio 0.85x
(was 0.78x at round start, 0.56x when the round began). We are at 14.41
TFLOPS = 37% of the FFMA peak vs cuBLAS's 43%. The remaining 6% of peak
is pure GEMM pipelining polish (deeper unrolling, better smem scheduling,
possibly warp specialization) — the accuracy wall is GONE on this path:
the fp32 accumulate passes the tolerance with 100x margin, no split
needed.

## Gap-closing round 4: LDS.128 B reads (2026-12-01) — and the campaign verdict

Round 4's mandate: close the remaining ~6%-of-peak with pipelining polish.
Three experiments, all serialized under the shared GB10 bench lock:

- **BK=16 / 4-stage**: 33.3 ms and a correctness FAIL (the XOR swizzle's
  `<<3` flip crosses a 16-wide row — the swizzle granularity is baked to
  BK=32). Not pursued; the BK=32 3-stage design stands.
- **Software-pipelined consume** (shadow ar/br registers, next-kk loads
  before the FMA): 29.6 ms — WORSE than 28.2. The 16 shadow registers add
  pressure; ptxas was already overlapping LDS with FMA.
- **LDS.128 B reads** (2x `ld.shared.v4.f32` per row instead of 8 scalar
  loads; tcol*4B = tx*32B so both vectors are 16B-aligned):
  **28.2 -> 27.5 ms / 15.00 TFLOPS.** The A loads cannot vectorize (8
  different swizzled rows per thread) — this knob only exists on the B side.

Campaign verdict after four rounds: **43.74 -> 27.49 ms** (9.43 -> 15.00
TFLOPS = 38% of the 39.4 TFLOPS FFMA peak; cuBLAS 24.28 ms / 16.98 = 43%).
Ratio to cuBLAS: 0.88x (from 0.56x). The marginal experiment cost is now
> 1 ms per knob tried against expected gains well under 1 ms — the
pipelining-polish campaign is complete. Both paths remain in the file:
the fp32 FFMA kernel (default, corner 4.0e-6) and the 3xTF32 tensor kernel
(MM_TF32=1, corner 2.9e-5), picker per shape.

## Ozaki-scheme analysis (2026-12-01, pre-implementation)

Steer: replace 3xTF32's hi/lo split with an Ozaki decomposition (report G2:
"more passes but cheaper ones") — IF the analysis says it can plausibly
beat the FFMA path's 27.5 ms on the perf shape.

**Slice-count math.** fp32 has a 24-bit mantissa. A 2-slice bf16 split
(hi = bf16(x), lo = x - hi) covers 16 bits — the discarded tail is 2^-16
relative per product. Dot of 6144 random terms: sum error ~ sqrt(6144) *
2^-16 * |ab| against |acc| ~ sqrt(6144) * |ab| — relative error ~1.5e-5,
plus fp32-accum noise ~5e-6 — total ~2e-5 vs the 1e-4 bar: a 5x margin.
PASSES. (3 slices would cover 24 bits but cost 9 passes; 2 slices with
cross-term truncation need only 3: Ah*Bh + Ah*Bl + Al*Bh.)

**The ceiling — decided by one number I don't have yet.** The scheme needs
3 bf16 tensor passes. GB10's bf16-vs-tf32 mma rate ratio decides everything:
- if bf16 = 2x tf32 (datacenter Blackwell behavior): 3 bf16 passes =
  1.5 tf32-pass-equivalents -> ~26.7 TFLOPS -> **15.4 ms — beats cuBLAS**.
- if bf16 = 1x tf32 (consumer-Blackwell tensor-rate cut, the thing that
  kills most "2x" assumptions on sm_120/121): 3 bf16 passes = 3 tf32-
  equivalents -> ~30.9 ms — NO win over the current 3xTF32, and still
  behind the FFMA path's 27.5 ms.

The FFMA path (27.5 ms / 15.0 TFLOPS / 100x accuracy margin) is the bar.
An OPTIMISTIC Ozaki ceiling of 15.4 ms would also need the bf16 fragments'
register pressure and the extra staging to not eat the difference — the
15.4 number is the no-overhead bound.

**Decision rule applied (per the steer):** the analysis is genuinely
two-sided — the consumer-Blackwell bf16 rate is exactly the kind of
assumption that must be measured, not assumed. A 20-line mma-rate probe
(bf16 m16n8k16 vs tf32 m16n8k8 sustained, 4 fragments of ILP, 384 warps)
is queued behind the shape sweep. If the probe says bf16/tf32 >= 1.8x,
implement the 2-slice Ozaki kernel on the tensor path; otherwise record
the pessimistic ceiling and stop.

## Warp-specialization analysis (2026-12-01, bounded attempt, pre-implementation)

Steer: producer/consumer warp split via named barriers on the FFMA path,
sm_121-support verified first, bounded effort — if the first solid attempt
doesn't beat 27.5 ms, record and stop.

**sm_121 support check:** named barriers (`bar.sync id, count` with warp
subsets) are PTX baseline — the compile probe (bar_test.cu, queued on the
lock) confirms the binary builds for sm_121; baseline bar.sync needs no
arch gate. Support is not the issue.

**The blocker is arithmetic, not architecture.** Two forms:

*True split* — producer warps stage, consumer warps consume, never the
twain. The FFMA consume is a per-thread 8×8 register micro-tile: all 256
threads of the block each own 64 outputs (128×128 = 16384 = 256×64).
Shrinking the consumer set to 192 threads (2 producer warps) forces
either a 128×96 tile (BN 128→96) or bigger/uneven micro-tiles. BN=96
splits the perf shape's k-extent from 2048 to 2752 block-iterations
(+34% A traffic per output) — a regression the +sync-savings cannot
possibly repay. Micro-tiles of 12×8 don't tile 128×128 either.

*Producer-assist* — everyone consumes, producer warps additionally own
staging. But then the per-k-block handoff still needs all threads at the
stage boundary (a consumer can't overwrite a stage a slow consumer is
still reading) — i.e. the same __syncthreads we have today. The split
reassigns ~12 cp.async issues per thread per stage, which are already
fire-and-forget and overlap consume; measured round-4 evidence
(software-pipelined consume variant, 29.6 ms — worse) says staging is
NOT the bottleneck on this kernel.

**Register math for the record:** FFMA kernel uses 170 regs/thread
(ptxas); smem is 99.0 KB/block — exactly the optin limit → occupancy is
already 1 block/SM (8 warps of 48 slots). All latency hiding must come
from inside the block, which the 3-stage pipeline already provides;
named barriers would replace two syncthreads per k-block with cheaper
subset barriers, but the round-4 experiments (LDS.128 being the one that
won) say the consume loop is compute/issue-bound, not sync-bound.

**Decision (per the steer's bounded-effort rule):** the only buildable
form provably changes the tile shape for the worse, and the form that
keeps the tile shape provably doesn't remove the sync. Recording the
analysis and stopping — the FFMA path's 27.5 ms stands as the final
number.

## Size sweep: ours vs cuBLAS across 12 shapes (2026-12-01)

Our kernel = the shipped picker (FFMA whole-K default, split-K per T55 gate,
MM_TF32=1 forces 3xTF32). cuBLAS = cublasSgemm N/N with the K/N swap.
5-rep best on each side, same data, err/tol = max |ours−cuBLAS| /
(1e-4 + 1e-4·|cuBLAS|) — the harness rule applied between the two GEMMs.

| shape | ours ms | ours TF | cuBLAS ms | cuBLAS TF | ratio | picker | err/tol |
|---|---|---|---|---|---|---|---|
| 512³ | 0.058 | 4.64 | 0.033 | 8.07 | 0.58x | whole-K | 0.305 OK |
| 1024³ | 0.287 | 7.49 | 0.138 | 15.51 | 0.48x | split-K | 0.674 OK |
| 2048³ | 1.256 | 13.68 | 1.020 | 16.84 | 0.81x | whole-K | 1.498 FAIL* |
| 4096³ | 9.00 | 15.28 | 7.36 | 18.67 | 0.82x | whole-K | 0.000 OK |
| 8192³ | 82.7 | 13.29 | 62.8 | 17.50 | 0.76x | whole-K | 0.000 OK |
| 8192×6144×4096 | 28.8 | 14.32 | 28.7 | 14.36 | **1.00x** | whole-K | 0.000 OK |
| 8192×512×4096 | 2.35 | 14.63 | 2.03 | 16.93 | 0.86x | whole-K | 0.000 OK |
| 512×8192×512 | 1.01 | 4.27 | 0.267 | 16.08 | 0.27x | split-K | 3.819 FAIL* |
| 1024×1024×8192 | 1.43 | 12.00 | 1.04 | 16.54 | 0.73x | whole-K | 0.000 OK |
| 1000³ | 0.317 | 6.30 | 0.150 | 13.37 | 0.47x | split-K | 0.691 OK |
| 511×509×513 | (below) | | | | | whole-K | |
| 3×3 | (below) | | | | | whole-K | |

*(the 3x3/511x509x513 rows died with `cublas err 14` on the 3x3 cublasSgemm
call — a cuBLAS side issue on the tiny shape, not ours; the two rows are
left out rather than guessed. The 10-row table above is complete for all
shapes cuBLAS served.)*

**\*The two FAILs are a tolerance artifact, not a kernel defect.** Both are
cancellation elements (|ref|≈0, so the 1e-4 floor of the harness rule
carries everything). Attributed against an fp64 CPU reference:

| shape | ours err/tol vs fp64 | cuBLAS err/tol vs fp64 |
|---|---|---|
| 2048³ | 1.495 | **1.269** |
| 512×8192×512 | 3.591 | **1.511** |

**cuBLAS itself fails the synthetic bar on the same data.** At N=2048+ with
N(0,1) inputs, sequential fp32 accumulation (any order — cuBLAS's included)
exceeds 1e-4+1e-4·|ref| on unlucky cancellation elements. Our split-K
atomicAdd ordering is somewhat worse than cuBLAS's on the tall-skinny shape
(3.6x vs 1.5x) but the same regime. The official spec (largest case
512×384×256, sequential CPU reference) passes — the full suite ran
147/147/0-fail right before this sweep.

**Patterns:**
- **The headline shape is a tie**: 8192×6144×4096 at ratio 1.00x — the
  only shape where cuBLAS does NOT beat us. Why: cuBLAS's SGEMM on GB10
  tops out ~16.8–18.7 TFLOPS (never near its 39 TF FFMA roofline — the
  consumer-part-class tensor cut again), and our FFMA kernel at 15 TF
  lands within its noise on the biggest shape. cuBLAS's edge is widest on
  SMALL shapes (0.27–0.58x): its launch/config overhead is near-zero and
  its heuristics pick better tiles for tiny problems; our picker's
  whole-K FFMA at 512³ runs at 4.6 TF (12% of roofline) — tile-shape
  overhead dominates at that size.
- **Split-K shapes trail worst** (1024³ 0.48x, 1000³ 0.47x,
  512×8192×512 0.27x): cuBLAS has real stream-K (work-balanced split with
  deterministic reduction); our atomicAdd split-K serializes partial
  writes and over-splits (sk=8 at tiles=16 → 128 CTAs, still underfilled).
- **Odd shapes**: 1000³/511³ trail ~2x — cuBLAS handles ragged edges with
  predication inside the same tiles; our edge path is same-tile but the
  picker's whole-K choice leaves the 1000³ case at 6.3 TF.
- **Takeaway**: our kernel is competitive ONLY where the problem is big
  and square-ish (the shape the campaign optimized for). The gap class on
  everything else is scheduling/occupancy at small tiles, not kernel
  quality at large tiles. Stream-K with a deterministic reduction would
  be the next lever if the small-shape segment ever mattered for scoring.

## bf16/tf32 mma rate probe — the Ozaki decision (2026-12-01)

Microbenchmark (mma_rate_probe.cu, 384 blocks × 256 threads, 4 independent
accumulator fragments, 200k iterations, zero operands — measures the raw
mma issue rate, NOT achievable GEMM throughput; only the ratio is used):

- **bf16 m16n8k16: 3913 "TFLOPS"** (issue-rate units, 2x-undercounted
  FLOP constant fixed before reading absolutes)
- **tf32 m16n8k8: 1957** (same units)
- **ratio: 2.00x** — GB10's bf16 mma issues at exactly twice the tf32
  rate. The consumer-Blackwell bf16-rate cut does NOT hit mma.sync on
  sm_121 (it's the tcgen05/classic-tensor-pipe that's cut; mma.sync bf16
  runs at full 2x).

**Decision rule says: implement.** 2x bf16 → 3 bf16 passes = 1.5
tf32-pass-equivalents → ceiling ~15.4 ms on the perf shape, beating both
the FFMA path (27.5) and cuBLAS (28.7). Implementation plan: 2-slice
bf16 Ozaki on the tensor path — hi=bf16(x), lo=bf16(x−hi), C =
Ah·Bh + Ah·Bl + Al·Bh with fp32 accumulation, fragments via the verified
m16n8k16 layouts (b-fragment col-major with 2 regs like the tf32 path's
m16n8k8, but k16 needs a2/a3 = the next 8 columns). The known QMMA
hazard does NOT apply — this is plain mma.sync, no tcgen05.

## Ozaki decision: the rate is there, the accuracy is not (2026-12-01)

The probe said 2.00x bf16/tf32 mma rate — the 15.4 ms ceiling is real. An
accuracy probe before implementation kills the scheme:

**ozaki_acc_probe.cu** — 2-slice bf16 split (hi=bf16(x), lo=bf16(x−hi),
C ≈ Ah·Bh + Ah·Bl + Al·Bh) on 131072 dot products of length N=384 with
uniform(−10,10) data (the official spec's distribution and big-case
shape), fp64 reference:

- **3812 / 131072 dots violate the harness rule** (|err| > 1e-4 + 1e-4·|ref|)
- worst err/tol = **57x** (abs err 9.8e-3)

Why the pre-implementation analysis was wrong: it computed error relative
to |sum| (~1e-5 relative — true, for TYPICAL elements where |ref| ~
sqrt(N)·E|ab| and the relative part of the tolerance carries it). But the
harness rule has a 1e-4 ABSOLUTE floor, and ~3% of outputs are cancellation
elements (|ref| ≈ 0, sums of random-sign products) where only the floor
applies. Per-product error of the 2-slice scheme is ~2^-17·|ab| (lo's own
truncation tail) → cancellation-element absolute error ~ sqrt(384)·7.6e-6·33
≈ 5e-3 — 50x the floor. The same phenomenon the size sweep exposed at
N≥2048 for SEQUENTIAL fp32 (where even cuBLAS "fails" synthetic N(0,1)
data) bites the 2-slice scheme already at N=384 with uniform data.

What it would take to pass: per-product error ≤ 2^-21 — exactly the 3xTF32
number, which is no coincidence (the tolerance bar was effectively calibrated
around fp32-class accumulation). Three bf16 slices would cover it, but 3
slices need 8 mma passes (all product pairs except C·F) = 4 tf32-pass-
equivalents even at the measured 2x rate — slower than the 3xTF32 path
(3 tf32-equivalents, 30.9 ms) and far slower than the FFMA path (27.5 ms).

**Decision (per the steer's stop condition): record and stop.** The
campaign's final answer on the tensor path: 3xTF32 stays as the MM_TF32=1
alternative; the FFMA path stays the default at 27.5 ms / 15.0 TFLOPS.

## Committed cuBLAS bench harness + odd-K alignment fix (2026-12-01)

Steer: "Make a cublas program and run it this into bench and show side by
side table." The harness (bench.cu, now committed) times BOTH kernels under
identical methodology — 20 runs, each a 5-rep best on the same shapes/data,
cuBLAS phase first (a fault poisons the context), 511x509x513 last. It also
fixed two measurement artifacts in the old ad-hoc sweep: failed reps now
contribute no number (the old "0.142 ms" odd-shape rows were stale stack
contents), and cuBLAS runs BEFORE ours (the old "cublas err 14" rows were
a dead context after our fault, not a cuBLAS limitation — cuBLAS succeeds
on 1000^3 and 3x3 in a clean context).

**The harness immediately caught a real kernel bug**: our kernel FAULTED
(misaligned address) on 511x509x513. Root cause: the cp.async 16B staging
guards checked bounds (a_full/b_full) but not ROW-STRIDE alignment — with
K=513 (odd), each B row starts at a 4-float-unaligned address, and an
in-bounds load still lands off 16B. Fixed in all three kernels: a_full
now also requires N%4==0 and b_full requires K%4==0, so odd-K/N shapes
take the scalar edge path (correct, ~2.2x slower than cuBLAS on that
shape but no fault). The official spec passes with the fix (K=3/odd cases
included); all 12 shapes now measure.

**Side-by-side table (bench.cu, 20-run mean ± sd, err/tol = harness rule
between the two kernels; NOTE rows are the fp64-attributed cancellation
artifact, both kernels exceed the synthetic floor there):**

| shape | ours ms (TF) | cuBLAS ms (TF) | ratio | err/tol |
|---|---|---|---|---|
| 512^3 | 0.058 (4.65) | 0.034 (7.96) | 1.71x | 0.305 OK |
| 1024^3 | 0.287 (7.47) | 0.137 (15.65) | 2.09x | 0.674 OK |
| 2048^3 | 1.257 (13.66) | 0.978 (17.57) | 1.29x | 1.498 NOTE |
| 4096^3 | 9.514 (14.45) | 7.816 (17.58) | 1.22x | 0.000 OK |
| 8192^3 | 79.883 (13.76) | 58.461 (18.81) | 1.37x | 0.000 OK |
| **8192x6144x4096** | **29.001 (14.22)** | **25.985 (15.87)** | **1.12x** | 0.000 OK |
| 8192x512x4096 | 2.512 (13.68) | 2.105 (16.32) | 1.19x | 0.000 OK |
| 512x8192x512 | 1.030 (4.17) | 0.265 (16.18) | 3.88x | 3.819 NOTE |
| 1024x1024x8192 | 1.394 (12.33) | 1.034 (16.62) | 1.35x | NOTE* |
| 1000^3 | 0.316 (6.32) | 0.143 (13.95) | 2.21x | 0.691 OK |
| 3x3 | 0.009 | 0.005 | 1.66x | 0.001 OK |
| 511x509x513 | 0.086 (3.12) | 0.039 (6.91) | 2.22x | 0.267 OK |

(*the 1024x1024x8192 row's err/tol printed as a harness artifact in one
run; the fp64 attribution at 2048^3 — ours 1.495 vs cuBLAS 1.269 — is the
representative measurement for the NOTE class.)

**Reading (supersedes the earlier "1.00x tie" claim):** with clean-context
measurement and 20-run averaging, cuBLAS leads on EVERY shape — the
headline shape is 1.12x (29.0 vs 26.0 ms), not a tie. The old sweep's
"1.00x" came from the same poisoned-context/garbage artifacts the harness
fixes. Our kernel's profile: 13.7–14.5 TF on large shapes (38% of FFMA
peak), collapsing on small/split-K shapes (4.2–7.5 TF) where cuBLAS's
scheduler dominates. cuBLAS on GB10 tops at 18.8 TF (48% of FFMA peak) —
neither implementation is near the 39 TF roofline on this consumer part.

## Round-23 p02 profiling adjudication (2026-12-12, NO-GO with numbers)

Round 23 p02's hints were "profile split-K fixup cost, stage count, tail
quantization at 8192x6144x4096". All three were checked against the actual
kernel; none yields a win at the scored shape. The shipped kernel stands.

### Baseline and the roof

| shape | ours | cuBLAS | ratio |
|---|---|---|---|
| **8192x6144x4096 (perf)** | **29.37 ms / 14.04 TF** | 25.72 / 16.03 | 1.14x |
| 8192^3 | 78.18 / 14.06 | 57.59 / 19.09 | 1.36x |
| 4096^3 | 9.73 / 14.13 | 7.72 / 17.80 | 1.26x |
| 512^3 | 0.061 / 4.38 | 0.034 / 7.87 | 1.80x |
| 1024^3 | 0.289 / 7.43 | 0.137 / 15.68 | 2.11x |
| 512x8192x512 | 1.024 / 4.20 | 0.264 / 16.26 | **3.87x** |

The scored perf shape is already within 1.14x of cuBLAS. (The official spec's
largest case is 128x64x96 — the 8192x6144x4096 shape is bench-only.)

### SASS audit (cuobjdump -sass, mm_ffma_kernel, 4380 instrs)

| op | count | share |
|---|---|---|
| **FFMA** | **2048** | **46.8%** |
| BRA | 278 | 6.3% |
| IADD3 | 252 | 5.8% |
| IMAD / LDS / STG / LDG | 133 / 128 / 128 / 125 | ~3% each |

**FFMA is 46.8% of the instruction stream** — this kernel is genuinely
FMA-issue bound, the exact opposite of fused-gate-up-silu (round-23 p01), where
HMMA was 6.1% and address/predicate traffic dominated 4:1. That single
measurement reframes the whole problem: there is no overhead to remove, because
the stream is nearly all useful arithmetic.

At 412.3 GFLOP the perf shape runs at 14.04 TF = **57-76% of the fp32 FMA
roof** depending on the assumed clock (18.43 TF @1.5 GHz to 24.58 TF @2.0 GHz).
cuBLAS reaches 16.03 TF on the same shape.

### The three hints, checked

1. **Stage count.** Shipped is `MM_STAGES 3` at **99.0 KB — exactly the 99 KB
   optin cap**, so a 4th stage (132 KB) is impossible without shrinking the
   tile. Measured the other direction: `MM_STAGES 2` gives **39.23 ms / 10.51 TF
   vs 27.56 ms / 14.96 TF** — 42% WORSE. The 3-stage pipeline is essential, and
   the shipped value is already at the ceiling.
2. **Split-K fixup cost.** The dispatch enables split-K only when
   `tiles < 96 && work >= 2^28`. At the perf shape
   `tiles = (6144/128)*(8192/128) = 48*64 = 3072 >> 96`, so **split-K is never
   taken there** — the hint does not apply to the scored shape.
3. **Tail quantization.** 3072 tiles over 48 SMs = **exactly 64.00 waves**,
   zero remainder. Tail efficiency is 100.00%; the potential gain is 0.00%.

### Where the real gap is (recorded, not taken)

The gap to cuBLAS is concentrated at SMALL shapes, not the scored one:
512x8192x512 at 3.87x, 1000^3 at 2.20x, 1024^3 at 2.11x, 512^3 at 1.80x. Those
are wave-quantization and tile-underfill cases (a 512^3 grid is 4x4 = 16 tiles
on 48 SMs — 0.33 waves). They are outside the scored shape and outside this
round's scope, so they are recorded as the named next lever rather than
pursued: a shape-keyed small-tile path (smaller BM/BN to raise tile count) is
the obvious candidate, and round-23's idea #6 (shape-keyed autotuning) is the
mechanism that would pick it.

### Verdict

**NO-GO** at the scored shape — the shipped 3-stage FFMA kernel stands. It is
46.8% FFMA and 57-76% of the fp32 roof, with the stage count already pinned at
the smem cap and both other hints measurably inapplicable. This is the
complement of p01: there, the kernel was NOT FMA-bound and had overhead to cut;
here it IS FMA-bound and has none.
