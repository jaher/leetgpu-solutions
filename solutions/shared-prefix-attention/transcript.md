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

## Round-18 tensorization adjudication (2026-12-07, NO-GO with numbers)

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

Verdict: **NO-GO** — shipped CUDA-core v17 stands as the measured winner.
Named next step (documented, not built): a 3 blocks/SM mma design would
need the Q band out of smem (global A-fragment loads, measured 2.3× slower
GEMM rate) — no configuration both keeps occupancy and avoids the
fragment overhead.
