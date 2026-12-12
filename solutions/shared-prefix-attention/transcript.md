# Transcript — Shared-Prefix Cascade Attention (LeetGPU #88, medium)

## Goal

Q (B,H,L,D) attends over the concatenation of K_prefix/V_prefix (H,P,D —
shared across the whole batch, e.g. a cached system prompt) and
K_suffix/V_suffix (B,H,L,D). Query i sees all P prefix keys plus suffix keys
0..i (key index j <= P+i). scores = Q·K^T/sqrt(D), softmax over visible keys,
output = attn·V. tol 1e-4.

Upstream shapes: functional (4,2,16,1,8), (2,2,0,5,4) [no prefix], (1,1,1,3,4),
(3,2,7,6,16) zeros, (2,4,32,32,32) scale 6, (3,3,100,30,24) uniform non-pow2,
(4,4,256,64,64), (2,2,17,128,64), (8,8,1024,128,128); perf (16, 32, 4096, 256,
128).

## Design

FlashAttention-style online softmax over key tiles, with the block parallelism
restructured twice as profiling directed (see Development). Final design
(v17): 256-thread blocks, 64-row × 32-key block tiles, three phases per key
tile:

1. **Score phase, register-blocked (gemm-v4 style)**: 128 threads each own a
   4×4 (row × key) sub-tile of the 64×32 score block; K streams through a
   16-float smem chunk; each thread keeps 16 score accumulators in registers
   (8 loads → 16 FMAs per k, instead of the naive 1 dot = 128 serial smem
   loads). Q values read straight from global (L1-resident 64-row tile).
2. **Stats phase**: one thread per row folds the 32 new scores into the
   running (max, sum) with the exp-rescale trick; weights staged in smem.
3. **PV phase**: a different thread mapping — 4 threads per row, 32
   accumulator floats each in registers — multiplies weights × V tile and
   rescales by the per-row alpha.

Small-D (D % 4 != 0) shapes fall back to a warp-per-row online-softmax kernel
(the original v1, kept as the correctness path for odd D).

## Development

1. **v1 warp-per-row** (one warp per query row, lane-strided dot + online
   softmax): PASS on all harness cases after adding small-D index guards
   (first build failed D=2/D=4 cases with garbage — the lane-strided layout
   assumed D >= 32). Multi-arch OK. But perf shape: **3456 ms/call** —
   every query row re-reads the whole K/V stream: 131072 rows × 4352 keys ×
   128 × 8B ≈ 581 GB per call vs 273 GB/s bandwidth.

2. **v5 block-tiled flash** (32 rows/block, 16-key smem tiles, cooperative
   score dots): 600 ms — 5.8× faster but the score dots were one-thread-
   one-dot (128 serial smem loads each, 1:2 load:FMA ratio). First build
   overflowed static smem (82.7KB > 48KB; ptxas error) → dynamic smem +
   smaller tiles.

3. **v6 (Q staged in smem, 32-key tiles, 68KB dyn smem)**: 865 ms — WORSE
   than v5. Bigger tiles cost more occupancy than they save in reads.

4. **v7 (v5 + dot unrolled ×4 with 4 accumulators, 64-key tiles)**: 858 ms —
   no better. The unroll didn't fix the fundamental per-dot latency chain.

5. **v8 (v5 tile sizes + smem Q + unroll ×4)**: 567 ms — marginal.

6. **Phase attribution experiment** (score-only vs full kernel): score-only
   = 390 ms, full = 373 ms — the **score phase is ~100% of the time**
   (146 GFLOP at 0.37 TFLOPS; the register-blocked GEMM from solutions/gemm
   does 9.2 TFLOPS on the same GPU).

7. **v10 register-blocked 4×4** (first attempt): 432 ms — no better, and the
   thread mapping was WRONG (tx = tid/8 over 256 threads gives 32 row-groups
   for a 32-row tile → out-of-bounds smem writes; undefined behavior).

8. **v12 gemm-style score loop**: 298 ms — still with the OOB mapping
   (discovered by re-deriving the tile arithmetic: 32×32 tile / (4×4 per
   thread) = only 64 threads needed; 256 threads mapped 4× too many
   row-groups).

9. **v14 proper chunked-k register blocking, 64×64 tile, 4×4/thread**:
   168 ms. Occupancy 1 block/SM (72KB smem).

10. **v15 (V tile chunked, 44KB smem, 2 blocks/SM)**: 177 ms — extra
    __syncthreads in the PV chunk loop ate the occupancy gain.

11. **v16 (KD=32 chunks)**: 169 ms — no change.

12. **v17 (64-row × 32-key tile, 38.7KB smem → 3 blocks/SM, score threads
    128 of 256)**: **144 ms** — the winner. v18 (KD=32) 146 ms, v19 (no A
    staging, Q from global in FMA loop) 151 ms — both worse or equal.

13. **WMMA attempt — rejected on availability**: fp32 (tf32) WMMA fragments
    `wmma::fragment<matrix_a,16,16,16,float,...>` are **incomplete types in
    CUDA 13 headers even for sm_90** (compile error reproduced on a minimal
    test). fp16 WMMA exists (used in gemm) but K/V/Q in fp16 inject ~1e-3
    relative error into scores — the spec's tolerance is 1e-4 and the
    upstream reference computes in fp32, so half-precision tensor cores are
    out for this problem. Recorded as evidence; not pursued.

14. **Port to solution.cu**: first harness run failed (4,2,16,1,8) — the
    port hardcoded D=128 slice counts (D=8 → out-of-bounds s_v/score reads).
    Added n_d4 bounds on the V staging, PV slices, and output writes, plus
    d0+dd < D guards on K chunk staging and Q reads. PASS all cases.

## Verification

```
$ ./harness/test.sh shared-prefix-attention
== shared-prefix-attention
PASS
$ ./harness/multiarch.sh shared-prefix-attention
== shared-prefix-attention: sm_90 OK
== shared-prefix-attention: sm_100 OK
```

Harness cases mirror the upstream functional list: example shape, single
query (L=1), zero prefix (P=0), single prefix token, all-zero inputs
(uniform softmax over P+i+1 keys), scale-6 large logits, uniform non-pow2
with tile tails, prefix>>suffix, suffix>>prefix, and the realistic
(8,8,1024,128,128) shared prompt.

## Benchmark (GB10, sm_121, perf shape B=16 H=32 P=4096 L=256 D=128)

```
$ ./harness/perf.sh shared-prefix-attention
v1 warp-per-row (8 rows/block)          3456.3247 ms/call
v2 warp-per-row (4 rows/block)          1710.6813 ms/call
v3 warp-per-row (16 rows/block)         7752.5391 ms/call
v4 warp-per-row + __ldg (8 rows/block)  2990.8003 ms/call
v5 block-tiled flash (32 rows, 16 keys)  594.5600 ms/call
v6 smem-Q + dyn smem (32 rows, 32 keys)  864.3264 ms/call
v7 unroll4 + 64 keys dyn smem            857.4943 ms/call
v8 smem-Q + unroll4 (32 rows, 16 keys)   566.2017 ms/call
v17 regblock 64x32 (shipped)             162.3396 ms/call   <- winner
```

(Development-run numbers for v10–v16/v18/v19 in the 144–515 ms range are in
the Development section; v17 re-measured 162–164 ms across runs.)

- Shipped: v17 — **21× faster than the v1 warp-per-row design**.
- v2 (4 rows/block) beat v1 (8 rows/block) 2× purely by more blocks/SM —
  the first hint that occupancy, not arithmetic, was the limiter.
- Score phase dominates (measured 390 score-only vs 373 full in step 6);
  register blocking + occupancy tuning moved the score phase from 0.37 to
  ~0.9 TFLOPS.
- WMMA (tensor cores) would be the next lever but fp32 fragments don't
  exist in CUDA 13 headers and fp16 breaks the 1e-4 tolerance.
- __ldg: helps the naive design (2990 vs 3456) but is irrelevant once the
  score phase is register-blocked (K/V already smem-staged).

## Teaching pass

- **Shared-prefix attention** (cascade/prefix caching): all batch rows
  attend to the same K/V prefix, so only the suffix is batch-specific. The
  softmax normalization couples prefix and suffix per row, so you can't
  just concatenate — online softmax with the prefix as the initial
  (max, sum, acc) state handles it exactly.
- **Naive per-row streaming dies on bandwidth**: one warp per query row
  re-reads the entire K/V per row (581 GB for this shape vs 0.5 GB of
  actual K/V data). Blocking rows so a block shares the key stream is the
  single biggest win (3456 → 600 ms).
- **The score phase is a GEMM**: once tiles are shared, Q·K^T is a dense
  matmul and inherits every GEMM lesson — register blocking (16 FMAs per
  8 register loads), k-chunked smem staging, and occupancy arithmetic
  (smem bytes per block ÷ 128KB decides blocks/SM; threads decide
  latency hiding). Getting the thread/tile mapping RIGHT matters more
  than anything: two of my "no improvement" results were actually
  out-of-bounds mappings.
- **Phase attribution before rewriting**: a one-line mode flag that skips
  the PV phase proved the score phase was 100% of the time — directing
  every later optimization at the right loop instead of guessing.
- **Check the header before designing around an API**: fp32 WMMA
  fragments don't compile on CUDA 13 (even for sm_90). Tensor-core plans
  for fp32-attention at 1e-4 tolerance need the split-fp16 trick or
  mma.sync with tf32 (same precision problem) — so fp32 SIMT it is.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: rows have stride head_dim and head bases are
b*H*D + h*D, so head_dim % 4 != 0 misaligns every float4 tile stage and O
store. The warp-scalar kernel covers head_dim % 4 != 0; the perf shape
D=128 always takes the float4 path. Harness PASS.

## Round-18 tensorization adjudication (2026-12-07, NO-GO — RETIRED by round-22 p03 below)

The round-18 campaign (roofline: this problem at 1.1% of FP32 tensor roof,
162 ms CUDA-core) prompted a full tensorization attempt. Tolerance gate
first: the 1e-4 abs+rel bar excludes plain tf32 (1e-3-class measured) and
fp16; **3xTF32 split-precision passes** — mma.sync m16n8k8 tf32 (available
on sm_121, unlike sm_90 where ptxas rejects it) with the
matrix-multiplication 3-pass scheme measured 4.0e-06 worst score error vs
fp64 on tile-0 and 1.2e-07/6.3e-08 end-to-end spot checks (bar 1e-4).
Precision was never the blocker. Three designs, all measured at the perf
shape (B=16 H=32 P=4096 L=256 D=128, GB10, flock-serialized, best-of-5):

| design | ms/call | vs shipped 162.2 | notes |
|---|---|---|---|
| v17 CUDA-core regblock 64x32 (shipped) | **161.3–162.2** | — | 3 blocks/SM, no fragment round trip |
| materialized-scores pipeline (3xTF32 GEMMs → Sp/Ss buffers → fp32 softmax+PV kernel) | ≥ 236.9 + 48–51 | −46% or worse | softmax+PV walk alone measured 236.9 ms (Sp 2.1 GB round trip + Vp re-read); the 3xTF32 prefix-QK probe adds 48.2 ms at its 2.85 TF effective small-tile rate |
| fused mma 32x32, 128 thr, 1 block/SM (57.7 KB smem) | 332.9 | −105% | correctness perfect (1.2e-07); occupancy collapse + fragment→smem score write |
| fused mma 32x16, 128 thr, 2 blocks/SM (37.2 KB smem) | 184.7 | −13.9% | the best tensor point; still loses to pure CUDA-core FMA |

Why the tensor path cannot win here: the shipped kernel's score phase is
pure register-blocked FMA with scores never leaving registers/smem in
fragment layout — no tf32 truncation, no 3-pass repetition, no 8-float
fragment stores, and 3 blocks/SM. Every mma variant pays 3× the issue
rate for the split, a trunc per operand load, and a fragment→smem handoff
before the (fp32, row-major) softmax can consume scores; the smem budget
for the 3xTF32 fragments + Q band forces 1–2 blocks/SM vs the shipped 3.
The gap between 184.7 and 162.2 is exactly that overhead.

Also fixed en route (never shipped): the uncommitted round-18 probe tree
had a suffix-plane overrun (row+8 store guard missing → tail-band key
columns clobbered the next bh plane; harness case (4,2,16,1,8) failed at
err/tol = 7874) — root-caused and fixed in the probe tree, then the whole
tensor path was reverted per this adjudication. sm_90a/sm_100a
compile-checks pass on the shipped form; the raw-mma variant would have
needed a WMMA fallback for sm_90 (matrix-multiplication precedent).

Verdict: **NO-GO** (superseded — see the round-22 p03 section below, which ships a
tensor path at -49.8%). The three designs tabled here are still correctly measured;
what was wrong was the conclusion that no tensor geometry could win.
Named next step (documented, not built): a 3 blocks/SM mma design would
need the Q band out of smem (global A-fragment loads, measured 2.3× slower
GEMM rate) — no configuration both keeps occupancy and avoids the
fragment overhead.

## Round-22 p03 tensorization — WIN (2026-12-12, commit TBD)

Round 22 reopened this problem after paged-chunked-prefill-attention (-82.0%)
and differential-attention (-79.8%) both shipped the fp16x2 Ozaki-2 mma path.
The round-18 NO-GO above is RETIRED: it adjudicated three tensor designs that
all paid a fragment→smem handoff at 1-2 blocks/SM. The round-22 geometry does
not.

### What the shipped kernel was actually bound by (measured, not assumed)

The round-18 verdict blamed "fragment overhead". The real limiter is worse and
simpler — the shipped v17 kernel is **load-issue bound, not FMA bound**:

| per-thread totals over 136 key tiles | count |
|---|---|
| score-phase smem loads | 8,704 |
| score-phase FMAs | 17,408 |
| PV smem loads | 174,080 |
| PV FMAs | 139,264 |
| **total loads : FMAs** | **182,784 : 156,672 = 1.17 : 1** |

A 1.17:1 load-to-FMA ratio means the FMA pipe is never the constraint. Two
specific costs:
- The score phase re-reads **Q from global memory 64× per key tile** (once per
  16-float k-chunk, `D/KD = 8` chunks × 4 floats) — 1.14 G load instructions
  per call.
- The PV phase reloads the weight and V tile for every one of its 8 slices.

Occupancy was also mis-documented: at 128 registers × 256 threads the kernel
fits **2 blocks/SM**, not the 3 the transcript claims (65536 regs/SM ÷ 32768).
Probed directly with `__launch_bounds__(256, N)`:

| variant | ms/call |
|---|---|
| shipped (no launch_bounds) | 161.2 |
| `__launch_bounds__(256,2)` | 151.4 |
| `__launch_bounds__(256,3)` | 183.6 (spills) |
| `__launch_bounds__(256,4)` | 204.9 (spills) |

Capping registers to buy a 3rd block costs more in spills than the occupancy
buys — a dead end, recorded so it is not retried.

Two other cheap hypotheses were tested and are recorded as **no-gos**:
- **Q staged in smem** (kills the global re-read): 186.7 ms — WORSE. The 32 KB
  Q tile drops occupancy below the value of the saved L1 hits.
- **Grid-order swap** (`(rowblk, bhh)` instead of `(bhh, rowblk)`, to keep
  same-head blocks adjacent for L2 prefix reuse): 160.0 vs 159.5 ms — no-op.
  The 24 MB L2 already absorbs the prefix working set.

### The rate measurement round 22 requires

fp16 `mma.sync.m16n8k16` microbenched on this box (48 SM × 4 blocks × 256
thr, 8 independent mma per iteration): **123.14 TFLOP/s**. The shipped kernel
achieves 1.78 TFLOP/s of useful work. The 3-pass Ozaki-2 split costs 3× the
issue rate, so the QK floor is ~3.6 ms against a 159 ms baseline — the mma
rate was never the question; **staging traffic** is (below).

### Design

`SPA_TF_BANDS = 8` bands of 16 rows per block (128 rows/block), 256 threads:
- **QK**: each of the first 8 warps owns one 16-row band and computes that
  band's 16×16 score tile via fp16x2 Ozaki-2 (`Ah·Bh + Ah·Bl + Al·Bh`,
  per-product error ~2⁻²² vs tf32's 2⁻¹¹). Bands differ only in their causal
  bound, so they share ONE staged K/V tile but each writes its own
  `sRo`/`sL`/`sP` slice — no cross-warp race.
- **PV**: all 8 warps, fp32 FMA over the staged V tile, warp *w* owning V
  columns `[w*16, w*16+16)` for **every** band. Band ownership (QK) and column
  ownership (PV) are deliberately decoupled so all 8 warps stay busy at any
  band count.
- Online softmax per (row): quad max exchange (`xor1`,`xor2`), quad-SUMMED
  row `L` in smem, `r_old` staged every tile.

**Block size is the dominant lever**, because every block re-reads the shared
prefix once, so KV staging traffic scales as 1/NBANDS:

| NBANDS | rows/block | smem | KV staging | ms/call |
|---|---|---|---|---|
| 1 | 16 | 25.1 KB | 38.7 GB | 105.6 |
| 2 | 32 | 34.2 KB | 20.5 GB | 90.0 |
| 4 | 64 | 52.5 KB | 11.4 GB | 95.6 |
| **8** | **128** | **89.0 KB** | **6.8 GB** | **80.1** |

89 KB is under the 99 KB `cudaFuncSetAttribute` ceiling on this part (the
attribute is *silently* refused above it and the failure surfaces later as a
sticky illegal-memory-access).

### Bugs the probes caught (each cost a debug cycle; all documented)

1. **`kmax` omitted the prefix offset.** The key index runs over
   `concat(prefix, suffix)`, so row *i* needs keys `0..P+i`, but the walk was
   bounded at `i`. This is why the P=0 causal case passed perfectly and every
   P>0 case failed — a shape-split that localizes the bug to the prefix path.
2. **The mask compared a concatenated index against a suffix-local position.**
   Row *r* must satisfy `j <= P + r`, not `j <= r`.
3. **`m_run` advanced before `r_old_l` was computed**, making
   `exp(m_run - mn)` identically 1 so the stored row `L` never rescaled across
   tiles. Symptom was exact: a 17-key trace returned 1/17 instead of 1/14.5.
   This is the round-22 "m_run updated in one place" trap, re-encountered.
4. **Two QK warps raced on shared `sRo`/`sL`/`sP`.** Copied from
   differential-attention, where `warp == map` distinguishes two softmax maps;
   this problem has ONE map, so the second warp recomputed the same tile and
   wrote the same cells. Fixed by giving each warp a distinct band.
5. **Two smem init overruns** (`sL[idx]` written for `idx < 2*R` when `sL`
   holds `R`) — both found by `compute-sanitizer`, both silent before it.

### Verification

```
$ bash harness/test.sh shared-prefix-attention
== shared-prefix-attention
PASS
$ bash harness/multiarch.sh shared-prefix-attention
== shared-prefix-attention: solution_sm90.cu (sm_90a) OK
== shared-prefix-attention: solution_sm100.cu (sm_100a) OK
== shared-prefix-attention: solution_sm121.cu (sm_121) OK
```

- End-to-end through the real `solve()`: **15/15 shapes PASS** (all 10 harness
  functional cases + 5 D=128 tensor-path shapes incl. the exact perf shape),
  worst absolute error **1.608e-05** vs the 1e-4 abs+rel bar (~6× margin).
- Band-count × shape sweep: **12 shapes × 4 band counts = 48 configs, 0 bad**,
  worst 1.958e-05.
- `compute-sanitizer --tool memcheck`: 0 errors.
- Gate: `head_dim == 128 && suffix_len > 16`; every other shape keeps the
  shipped CUDA-core kernels (D%4!=0 keeps the warp-scalar fallback).

### Benchmark (GB10, sm_121, perf shape B=16 H=32 P=4096 L=256 D=128)

```
shipped v17 regblock 64x32               159.5 ms/call
tensor NB=8 fp16x2 Ozaki-2 (shipped)      80.1 ms/call   <- -49.8%
```

Best of 5 under `flock /workspace/.git/gb10-bench.lock`; 80.06 / 80.79 across
two independent runs.

### Teaching pass (additions)

- **A 1.17:1 load-to-FMA ratio is the tell.** Before optimizing any FMA-heavy
  kernel, count loads against FMAs in the inner loop. If loads ≥ FMAs, the
  FMA pipe is not the constraint and tensorizing the arithmetic will not help
  — you must remove *loads* (stage once, widen the block).
- **"At the roof" claims need the right denominator.** The roofline sheet put
  this problem at 1.1% of the FP32 roof and the round-18 pass concluded the
  tensor path could not win. Both were true and both were beside the point:
  the kernel was 10× off the roof because of load issue, and the fix was a
  bigger block, not a faster pipe.
- **Occupancy claims must be recomputed, not inherited.** "3 blocks/SM" in the
  transcript was wrong (128 regs × 256 thr = 32768 = exactly 2 blocks on a
  65536-reg SM). Recompute from the register count every time.
- **Split the debug by shape, not by code.** P=0 passing while P>0 failed
  localized the bug to the prefix path in one step; the `kmax` and mask bugs
  were both prefix-index errors.
- **Decouple the two ownership axes.** QK band ownership and PV column
  ownership are independent; conflating them (as the first draft did) leaves
  most warps idle and forces a redundant second QK warp that races.
