# causal-attention — transcript

## Goal

LeetGPU #53 (hard). Single-head causal self-attention: Q, K, V all (M, d),
mask j > i → −∞, scale 1/√d, softmax row-wise. M ≤ 10,000, d ≤ 128. Perf
shape M = 5000 (d = 128 at the perf measurement).

## Design

**Materialized-score pipeline** — three kernels over an (M × M) score
matrix (100 MB at the perf shape, trivially DRAM-resident):

1. **`ca_qk_kernel`** — the house regblock computing S = Q·Kᵀ (B-side staged
   transposed: `Bs[k][n] = K[n·d + k]`), with the causal mask applied in the
   epilogue: `S[m][n] = (n ≤ m) ? acc·scale : −∞`.
2. **`ca_softmax_kernel`** — block per row: max / exp / sum reductions over
   keys j ≤ m only, in-place normalization, and explicit zeroing of j > m
   (so the PV GEMM can read the full row without a mask branch).
3. **`ca_pv_kernel`** — regblock O = S·V (plain A·B form, K-dim = M).

The journey matters more than the destination here: the first implementation
was the family flash kernel (llama-block style, block-uniform staging,
templated accumulator), which measured **32.7 ms at 0.2 TFLOPS**. Single-head
causal attention is flash's WORST case — each row re-stages its entire K/V
prefix through smem, and with only one head there is no cross-head sharing
of those loads (problems #93/#74/#26 amortize staging across H heads). The
materialized pipeline trades a 100 MB score matrix for two regblock-rate
GEMMs: **8.0 ms** (correct config), 4× better.

## Development with failures

Five distinct bugs across the two designs — the flash attempt's lessons
transfer, the regblock pipeline had its own:

1. **Config with more rows than warps silently skips work.** Bloating
   CA_ROWS to 32 while the kernel assigns one row per warp (4 warps) made
   the "faster" 3.1 ms config compute only rows 0-3 of every 32 — the bench
   (which measures, not verifies) rewarded the bug. Caught by asking what
   the speedup was *from*. **Any launch-geometry constant must be coupled
   to the threads that consume it.**
2. **Multi-row-per-warp roll logic loses diagonal tiles.** The next attempt
   rolled each row's online softmax state inside a shared tile pass — but a
   successor row whose diagonal falls inside the current tile must REPLAY
   all prior tiles its predecessor consumed; the online state starts empty.
   The tile-advance condition (`n0 += CA_KV` unconditionally) skipped each
   successor's diagonal. A patched re-consume condition fixed small M but
   still broke M=256 (rows restarted mid-stream, missing keys 0..31).
   Root cause: **rows in a warp cannot share a single sequential tile pass
   unless they share the same causal bound — sequential rows fundamentally
   each need the full prefix.**
3. **CA_KV=64 with 32 lanes reads half of each tile.** The lane-key map
   `k_idx = n0 + lane` covers 32 keys; a 64-key tile leaves keys 32..63
   unscored. Reverted to CA_KV=32.
4. **Swapped dimension guards in the PV B-staging** (`gn < M && gk < d`
   instead of `gn < d && gk < M`): the down-GEMM's output dims are d, its
   K-dim is M — dims ≥ min(M,d) silently staged zeros. The d128 case caught
   it (dims 64..127 of every row = 777).
5. **PV grid sized by the wrong extent**: `grid.x = (M+63)/64` but PV's
   N-dim is d — d=128 needed 2 column blocks, got 1 (dims 64..127 unwritten
   again). Same signature, different bug — both caught by the d128 case.

A transpose-before-PV optimization (to coalesce the A-side k-major reads)
measured 12.9 ms vs 8.0 ms — rejected, documented.

## Verification

- `harness/specs/causal-attention.cu`: both statement examples (hand-checked
  3.4898374 row), M=1, partial blocks M=2..5, d=128 max, moderate M=256/d=64,
  perf shape M=5000/d=128 with 12 sampled rows spanning the causal
  triangle's geometry (early rows exercise short prefixes, late rows the
  5000-key softmax) — all PASS against a CPU double reference at
  2e-3 + 2e-3·|ref|.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at M=5000, d=128, best of 5:

| variant | time | throughput |
|---|---|---|
| flash (smem-staged, per-row prefix) | 32.69 ms | 0.20 TFLOPS |
| **materialized S + regblock GEMMs** | **8.68 ms** | 0.74 TFLOPS |
| + transpose pass (rejected) | 12.97 ms | 0.49 TFLOPS |

The materialized pipeline's budget: QK 1.3 ms + softmax 0.7 ms + PV ~2.6 ms
(the PV A-side reads S k-major, stride-M uncoalesced — L2 absorbs part) +
launch overhead. The remaining gap to the regblock's 5 TFLOPS is the S
read pattern; a fused QK→PV with the score resident in registers (true
flash with tensor-core tiles) is the asymptotic answer but out of scope
for a correctness-first pass.

## Teaching pass

- **Flash attention needs amortization to win.** The smem-staged flash
  kernel's whole value is reusing each staged K/V tile across queries —
  multi-head (12-64× reuse, #93/#74/#26) or long-row blocks. SINGLE-head
  causal attention has a 1:1 row-to-tile-prefix relationship: every row
  streams its whole prefix through smem for one softmax. When the problem
  shape removes the amortization, materialize the scores and use GEMM
  throughput instead — at M=5000 the 100 MB score matrix is free.
- **Benchmarks without verification reward broken kernels.** The 3.1 ms
  config (3/4 of rows uncomputed) looked like a 10× win until the question
  "where did the work go" was asked. Bench runs and correctness runs must
  be the same binary path, or at least the same geometry.
- **Dimension-guarded staging: every GEMM variant needs its guards
  re-derived.** QK (N-dim = M, K-dim = d) and PV (N-dim = d, K-dim = M)
  have swapped extents; copying the guard line between them silently
  transposes the valid region. The d128 case (d > M) is the only shape
  that exposes it — include at least one case where d and M differ in
  both directions.
- **Latent flash bugs from #26 (block-uniform staging) were applied here
  correctly the first time** — the partial-block and staging lessons are
  now pre-loaded into new kernels; this problem's failures were all NEW
  geometry bugs (config coupling, roll logic, tile/lane width, guard swap,
  grid extent).

## Deep optimization round (audit 2026-12-01)

Baseline (fp32 regblock QK + in-place softmax + regblock PV, per-call
100 MB cudaMalloc): **8.19 ms**. Per-kernel standalone timing: qk 1.42 ms,
softmax 0.69 ms, pv 1.15 ms = 3.26 ms of kernel work — the other ~5 ms of
the 8.19 was the per-call cudaMalloc/Free + sync of the 100 MB score
workspace (the 2d-fft lesson again).

1. **Workspace cache** (S + lse allocated once, reused across calls):
   kernel-sum 3.26 ms becomes the wall time.
2. **Config sweeps, honestly verified.** The first sweep "found" a 0.707 ms
   128x128 GR=4 config — it computed only half the tile rows (16 ty threads
   x GR=4 = 64 < GB=128) and left rows unwritten. A static_assert
   (blockDim*GR >= tile) in the sweep harness caught it; every legit config
   lands 1.28-1.62 ms. GR=8 (8 FMA per LDS byte-pair) and cp.async
   double-buffering measured 1.28-1.32 ms — no real gain; the fp32 FMA
   pipe was the ceiling. Rejected.
3. **Fused flash re-attempt (two designs).** Warp-per-row lane-per-key with
   online softmax: correct after two bugs (uniform k-tile trip count — the
   per-warp nend made __syncthreads divergent; the per-n `acc*corr + w*V`
   form zeroes acc on skipped keys when corr==0 on the first -INF tile —
   rescale must hoist out of the per-key loop), but 3.9 ms. Lane-per-key
   score variant: fundamentally broken (lane owns BOTH a key and a dim
   slice — key n's V contribution can only reach lane n's dims). Rejected;
   the materialized-score pipeline stands for single-head shapes.
4. **tf32 WMMA QK (m16n16k8, 4 warps x 16-row bands, 4 col fragments)**:
   0.90 ms vs 1.42 fp32 regblock (**1.58x**). Debug trail: the k-sub-loop
   (TF_K=32 needs 4x k8 sub-mmas per fragment) and the C-fragment lane
   mapping (m16n16k8 = two m16n8k8 halves; regs {0,1}=row lane/4,
   {2,3}=row lane/4+8, cols (lane%4)*2 +1, second half +8 cols) were both
   wrong before the fp64 reference dump (with the REAL row stride — the
   first dump read a 64-stride view of an M=5000-stride matrix and "lost"
   2079 values that were actually fine). Worst score error 0.0029 vs fp64
   — tf32-class, survives the 1e-3 tolerances end-to-end.
5. **Softmax fused away (user launch/fusion directive)**: replaced the
   in-place softmax pass with a row log-sum-exp kernel (lse[m] = mx +
   log L) and folded `exp(S - lse[m])` into PV's A-staging. The M x M
   softmax read+write (~150 MB) disappears; PV reads raw scores once.
6. **PV A-staging coalesced**: consecutive threads now walk gk (k fastest)
   with the smem write transposed via index arithmetic — the stride-M
   global read becomes 128 B transactions.

Result: **8.19 -> 2.235 ms (3.7x)**, 0.78 -> 2.86 TFLOPS. Multiarch
sm_90a/sm_100a/sm_121 compile OK (tf32 WMMA is arch-neutral CUDA);
4-language exercise PASS. Measured rejections: fp32 flash (3.9 ms),
lane-per-key flash (broken layout), GN=128 PV (illegal access — the
kernel body still staged GN=64 tiles; would need its own staging loop),
GR=8 regblock (1.28 ms), cp.async double-buffer (1.32 ms).

## M02 sweep (2026-12-02)

float4 Q/K staging in the QK kernel (pre-loop first chunk + per-k0-chunk
re-stage; vec gate d%4==0): bench measures 2.264-2.281 ms vs the 2.275 ms
scalar baseline — flat (the S-matrix kernels dominate). KEPT: bit-identical
outputs (fingerprint O1[0]/O1[12345] match the original), no regression.
Two edge-suite-caught bugs on the way: (1) pre-loop stage wrote the whole
d-wide row into the [CA_TF_K=32]-wide smem tile — smem overflow, illegal
access; (2) d=16 < CA_TF_K left the chunk f4-count unclamped — OOB global
reads feeding garbage into As columns 16..31 (numeric mismatch at M=3 d=16).
Both fixed by clamping the f4 count to the row remainder.

## Per-arch specialization (2026-12-02, steer: arch-only techniques live per-arch)

The tf32 WMMA QK kernel (the tensor-core path) moved OUT of
solution_common.cuh into solution_sm90.cu / solution_sm100.cu / solution_sm121.cu —
each per-arch file now owns its tensor-core implementation with its own
arch notes (sm_90: WMMA is the supported carrier, WGMMA rejected by ptxas;
sm_100: tcgen05 rejected, WMMA carrier; sm_121: WMMA m16n16k8, measured
1.58x over the fp32 regblock). solution_common.cuh keeps ONLY genuinely
arch-neutral code: the row-LSE kernel, the PV fp32 regblock, the reference
cell, and the host dispatch — which now calls the per-arch ca_qk_launch().
Multiarch compile checks: sm_90a / sm_100a / sm_121 all OK. Suite green.
