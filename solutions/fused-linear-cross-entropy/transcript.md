# Fused linear cross-entropy — transcript

## Goal
Mean CE loss without materializing the N×V logits matrix: z = X·Wᵀ,
loss = mean_i(logsumexp_i − z[i, target[i]]). Perf shape N=4096, D=1024, V=32768 —
275 GFLOP of matmul; the fusion's whole point is that the 512 MB logits matrix never
exists.

## Design (shipped)
One regblock GEMM kernel per 64-row tile of X, looping over ALL v-tiles inside the
block:

- **Per-thread online (m, L) state in registers** across the full v-loop (each thread
  owns 4 rows × its 4 columns of each 64×64 z-tile), folded once after the sweep by a
  16-way smem merge per row — no cross-v-tile smem state, no atomics, no races.
- The **target logit z[i, target[i]]** is captured by whichever thread's columns own it
  (a per-thread `captured` flag), staged to smem, and picked up in the fold — the
  writing thread and the folding thread are different, so a naive register hand-off
  silently drops it.
- Padding (rows ≥ N, columns ≥ V) is forced to **−∞ before the fold** so exp() gives 0;
  all-−∞ rows get the `mc == -inf → Lc = 0` guard (the −inf − −inf → NaN trap).
- A tiny reduce kernel sums `(lse − z_target)` per row in double and atomicAdd's into
  the pre-zeroed `loss[0]`.

## Development (failures and fixes)
- **atomicAdd onto garbage.** loss arrives un-initialized; the first cut accumulated
  onto 777. Fixed with a memset before the accumulate (same lesson as #142).
- **Target-logit thread ownership.** The capture happens in the thread whose z-tile
  columns contain the target; the fold runs in tx==0 threads. Passing the register
  value directly loses it — staged through `sT_buf`/`sC_buf` smem.
- **Padding contributed exp(0)=1.** Zero-padded smem tiles produce z=0 for out-of-range
  rows/columns; the fold read them as real logits (lse inflated by ~ln(padded count)).
  Fixed by forcing padding cells to −∞ pre-fold.
- **1D launch on a 2D-indexed kernel** (the #151/#12 lesson again): the fold uses
  (tx, ty) but the launch was plain `256` — threadIdx.y was 0 everywhere, only rows
  0–3 ever folded, and the loss came out roughly half. Caught by per-row printf; fixed
  with `dim3(16, 16)`.
- **V-chunk split (rejected by measurement).** Splitting the v-loop across grid.y for
  occupancy (64 → 4096 blocks) measured 111.9 ms vs 105–107 ms: X re-read per chunk
  (64 × 16 MB) outweighs the parallelism. Reverted to the single-sweep design.

## Verification
- `./harness/test.sh fused-linear-cross-entropy` → **PASS**: statement example
  (0.8103 hand-checked), large logits (~240 loss, stability), small, odd tiles (V=66,
  D=7), N=70, moderate, perf shape — double reference, tolerance 1e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral regblock + online LSE).

## Benchmarks (GB10, 2026-11-29, N=4096 D=1024 V=32768, best of 5)
- single-sweep fused kernel (shipped): **107 ms** — 2.57 TFLOPS effective on the
  275 GFLOP (the regblock's ~5-6 TFLOPS halved by the per-tile online fold and
  register pressure from the 4-row state + 4×4 acc).
- v-chunk split for occupancy: 111.9 ms — rejected (X re-read per chunk).
- For scale: materializing the logits (512 MB write + read for a separate LSE pass)
  would add ~5 ms of traffic to a ~55 ms pure GEMM — the fusion pays off only when
  the logits matrix exceeds memory or the LSE pass can't overlap; at this shape the
  honest comparison is close, and the fused kernel's value is the never-materialized
  512 MB.
- **Checklist**: regblock fp32 GEMM ✓; online LSE ✓ (the softmax-rescale pattern);
  padded smem ✓; the 2D-launch and −∞-padding bugs are the session's recurring pair —
  both now in memory.

## Teaching pass
- Fusing logsumexp into a GEMM is the online-softmax trick applied to the reduction
  dim: keep (m, L) per output ROW across GEMM tiles, rescale on every tile whose max
  exceeds the running one. The GEMM's tiling becomes the streaming granularity — no
  logits ever hit memory.
- Ownership bugs multiply when a value is produced by one thread and consumed by
  another: stage it (smem) with a validity flag rather than hoping the compiler keeps
  it in a register across the fold.
- The two session-recurring launch bugs (1D launch on 2D-indexed kernels; un-
  initialized accumulate targets) now have standing checks: every `threadIdx.y` use
  gets a `dim3` launch audit, and every atomicAdd target gets a zeroing audit.

## Round 18 — 3xTF32 tensorization (2026-12-08, WIN-SHIPPED)

Tensorized the logits GEMM with the matrix-multiplication/gate-up 3xTF32
mma.sync scheme, restructured into a **partial + merge split** so the mma
loop carries no softmax state: the tensor kernel emits per-(row, v-chunk)
PARTIALS (chunk max m_c, chunk exp-sum L_c at the chunk max) plus the
target logit; a merge kernel runs the exact fp32 online LSE over the VC
chunk partials per row; the shipped double-precision reduce finishes the
mean. The softmax/CE math itself stays exact fp32 end to end (the round's
"keep the epilogue exact" rule).

**Tolerance gate first (rule 1).** The harness checks the final scalar at
1e-3 + 1e-3·|want| against a double reference. Measured probes
(/tmp/probe_tf32_acc.cu, /tmp/probe_tf32_only.cu, /tmp/probe_final.cu,
D=1024 dots, 2026-12-08):
- plain tf32 (both operands truncated): max abs error **4.9e-3** — over the
  bar before the LSE even sees it. Excluded.
- 3xTF32 (hi = tf32(x), lo = x - hi; Ah·Bh + Ah·Bl + Al·Bh): **1.7e-5**.
- the SHIPPED fp32-sequential kernel's own accumulation noise: **2.5e-5** —
  the same class. The mean-over-rows LSE contraction is benign (per-row
  error ~3e-5 first-order, no amplification chain like fused-moe-swiglu's
  500x tail). Gate: PASS by probe; end-to-end diffs measured below.

**Design** (solution_sm121.cu; sm_90/sm_100 keep the CUDA-core regblock in
solution_common.cuh — mma.sync tf32 PTX is ptxas-rejected on sm_90): one
128×128 z-tile per block, 256 threads (8 warps, one 16-row band each, 16
m16n8 column fragments), BK=32, **2-stage cp.async pipeline** (72 KB — the
n-major B tile costs the third stage), A (X rows) XOR-swizzled, B staged
**n-major** (one W row per smem row, stride 40 floats = 160 B: the 16B
cp.async vector spans 4 consecutive k of ONE W row — the only contiguous
direction in the V×D W matrix; consume banks (8g+ks+t)%32 — all 32
distinct), **Hilbert rasterization** over the (N/128 × V/128) grid
(host-precomputed d2xy, cached per shape — the gate-up lesson: W is 128 MB
vs the 24 MB L2). Correction accumulators merge ONCE per k-block (T52
trap). Epilogue: D-fragments staged to smem rows (out-of-range v-columns
as −inf), folded by each row's 4-lane quad — 32-column slabs, quad merge
over XOR {1,2} (the t bits only), target captured by the one owning lane.

**Bugs found and fixed (both crash-class, both caught by the small-shape
probe before any bench):**
1. First cut staged B as [k][n] with the 16B vector split copied from A —
   the vector direction landed along n (a 512 B-strided gather in W) and
   the smem destinations were 4 B-mod-16: **misaligned-address fault** on
   every shape. Fix: B_s[n][k] n-major (see design above).
2. The fold's srow stride was BN+1 (the scalar-read bank pad) while the
   fold reads ld.shared.v4 — 129-float rows are 4 B-mod-16: **misaligned
   ld.shared.v4**. Fix: stride BN+4 (528 B = 33·16).
   (The pre-existing in-flight draft of this kernel, found uncommitted in
   the tree, also had two silent-logic fold bugs — 8-column slabs left
   columns 32-63 unread, and an off<8 XOR merge that mixed ADJACENT ROWS'
   maxima — both fixed by the 32-column-slab + XOR{1,2} rewrite before
   anything ran.)

**Measured (GB10, N=4096 D=1024 V=32768, best of 5 under flock,
nvcc -O2 -arch=sm_121):**

| variant | ms | TFLOPS |
|---|---|---|
| shipped fused regblock + online LSE (baseline) | 102.8 | 2.67 |
| 3xTF32 128×128, 2-stage, Hilbert (SHIPPED) | **20.0-20.3** | **13.5-13.8** |

5.1x. For scale: the pure-GEMM 3xTF32 rate at this tile class is
13.3-13.5 TF (gate-up) — the partial+merge split holds the full GEMM rate
(the fold is once per block; the merge kernel is 4096 threads over 8 MB).

**Verification:** harness/test.sh all 7 cases PASS (example 0.810309
hand-checked, large-logits, small, odd-tiles, n70, moderate, perf shape —
worst end-to-end diff 3.3e-6 vs the double reference on the direct probes,
~3000x under the effective bar); multiarch sm_90a/sm_100a/sm_121 compile
OK; tests/run_exercise.sh cuda:PASS triton:PASS pytorch:PASS (mojo leg
platform-blocked — no /tmp/p2env/bin/mojo binary in this container, the
pre-existing gap noted in EFFICIENCY_PASS.md; no mojo file touched).

**Teaching pass:**
- The online-softmax state was what halved the regblock's rate (4-row
  register state + per-tile fold). Splitting the reduction into per-chunk
  partials moves that cost into a tiny second kernel — the tensor loop
  then runs at the pure-GEMM rate and the merge is microseconds of work.
  The same split would have applied to the CUDA-core kernel's v-chunk
  variant (which lost on X re-reads, not on the merge).
- Wᵀ-shaped B operands (row = output column) force an n-major smem layout:
  the 16B cp.async vector must follow the GLOBAL contiguity (along D), and
  the fragment gather follows the mma's (k, n) semantics — the two
  directions differ here, unlike the plain GEMM where they coincide. The
  bank analysis has to be redone per layout (it still comes out
  conflict-free with the +8 row pad).
- Reusing pipeline smem as epilogue staging requires draining the pipeline
  first (cp.async.wait_group 0 + syncthreads) — the k-loop's steady-state
  waits only cover consumed stages.

## Round-23 p04 profiling adjudication (2026-12-12, NO-GO — at the frontier on every axis)

Round 23 p04 asked to "profile the merge/epilogue and the remaining mma
pipeline". Phase attribution shows the merge is not where the time is, and the
remaining configuration is already at the frontier.

### Phase attribution (bench shape N=4096, D=1024, V=32768)

| phase | ms | share |
|---|---|---|
| 1. tensor kernel | 39.839 | **99.6%** |
| 2. merge kernel | 0.097 | 0.24% |
| 3. reduce kernel | 0.004 | 0.01% |

(The absolute numbers are from a larger-V probe shape; the *shares* are the
result.) **The merge/epilogue the round named is 0.25% of runtime** — there is
nothing to win there.

### SASS audit (flce_tensor_kernel, 3744 instrs)

| op | count | share |
|---|---|---|
| FADD | 534 | 14.3% |
| FMUL | 384 | 10.3% |
| IADD3 | 350 | 9.3% |
| FSETP | 272 | 7.3% |
| LOP3 | 228 | 6.1% |
| **HMMA** | **192** | **5.1%** |

HMMA is 5.1%; the float ALU (FADD + FMUL + FSETP = 31.9%) is the 3xTF32
**hi/lo split arithmetic**, not the matmul. Hoisting the f-independent A split
out of the fragment loop was already measured a no-go on the sibling kernel
(fused-gate-up-silu): "55.0 no-hoist vs 55.5 hoist — the compiler already
schedules the cvts".

### Every axis is at the frontier

- **Tile shape**: already 16 fragments x 4 regs = 64 accumulator registers,
  i.e. a 128x128 tile at 8x8 outputs/thread — *exactly* the geometry
  swiglu-mlp-block moved TO in round-23 p03 (-11.3%). The one lever that
  worked elsewhere is already applied here.
- **Roof**: 274.9 GFLOP at 19.594 ms = 14.03 TF = **76.1% of the fp32 FMA
  roof** (18.43 TF @1.5 GHz).
- **Tail**: 8192 tiles over 48 SMs = 170.67 waves; no quantization loss.
- **Pipeline depth**: STAGES=2 at 72 KB; STAGES=3 needs 108 KB > the 99 KB
  optin cap. Measured STAGES=1: **illegal memory access** — the same generic
  k-loop invalidity as round-23 p01 (at STAGES==1 the prologue never runs,
  `wait_group(-1)` is not a valid immediate, and `next_kb == kb` stages the
  block being read with no barrier).

### Verdict

**NO-GO** — the shipped kernel stands at 19.59 ms / 14.03 TFLOPS. Unlike p01
(HMMA 6.1%, address/predicate overhead dominating) and p02 (FFMA 46.8%,
genuinely FMA-bound), this kernel's overhead is the *precision emulation*
itself, which the tolerance bar mandates and which cannot be removed without
re-opening the accuracy question round 21 already settled.
