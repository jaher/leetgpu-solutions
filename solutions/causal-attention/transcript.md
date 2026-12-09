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

## Round-21 tensor pass (2026-12-09)

**Adjudication first.** The round-21 note called this problem "already
tensorized — squeeze only," but the pipeline audit said otherwise: the QK
GEMM was on tensor cores (tf32 WMMA) while the PV GEMM (O = P·V over the
M-sized K-dim — the BIGGER of the two GEMMs) still ran on the fp32
regblock, and the whole pipeline paid a 100 MB score matrix round trip.
Stage-split probe of the shipped pipeline: QK 0.90 + lse 0.69 + PV
1.15 ms (transcript numbers) with the S-matrix round trip as the glue.
The family's round-21 flash kernels (spec-tree, MHA, attention-with-sinks)
all beat their materialized/CUDA-core predecessors by 3-13x — the
"flash loses at single-head" conclusion was measured against a WARP-PER-ROW
flash (32.7 ms), never against a 64-row-block mma flash. Re-opened.

**Tolerance gate.** Harness bar 2e-3 + 2e-3·|ref| vs a CPU double
reference. 3xTF32 split-precision (hi = tf32(x), lo = x − hi;
C = Ah·Bh + Ah·Bl + Al·Bh) on BOTH GEMMs. Full-kernel probes against the
double reference: **0 bad cells** at M=1/63/64/65/129/256/512/1023/1024,
worst abs err 2.0e-7, worst err/bar 1e-4 — three orders under the bar
(the 2e-3 bar is the loosest in the attention family; the 6-call split
that attention-with-sinks needed for its 1e-5 bar is not required here).

**Structure** (speculative-tree-attention geometry, d=128): grid
(ceil(M/64),), 512 threads, 16 warps as a 4x4 (wt, kr) grid; K/V tiles
share one 32 KB smem buffer; scores overwrite in place by exp weights;
online softmax with running max/sum; PV accumulators whole in one warp's
registers. Causal walk runs to the block-wide union bound m_hi (the
llama-block lesson: per-warp bounds leave smem rows unstaged); per-cell
rule pos <= gi writes the score, else −inf (exp → exactly 0). Softmax is
the MHA uniform 8-lane row-split (8 octets/row, xor-tree combine, shuffles
uniform across the warp so M=1 stays deadlock-free). Q/K/V out-of-range
rows stage zeros; no store for rows ≥ M. The smem attribute is set PER
CALL (the MLA probe lesson: once-only SetAttribute silently unlaunches
later shapes).

**Measured ladder** (GB10, sm_121, perf shape M=5000 d=128, best of 5,
under flock):

| variant | time |
|---|---|
| materialized pipeline (shipped: tf32 WMMA QK + lse + regblock PV) | 2.186 ms |
| 64-row 6-fragment 3xTF32 mma flash | 1.982 ms |
| + 8-lane softmax row-split | **1.836 ms** |

−16.1% (0.78 → 3.49 effective TFLOPS over the causal triangle). Stage
split at the final geometry: QK-only 0.840 / PV-only 1.123 / full 1.836 —
the phases serialize; the K/V staging + softmax passes ARE the remaining
floor (~0.9 ms of the 1.836). 128-row blocks (the MHA halving lever) are
structurally out: sQ+sKV+sSc at 128 rows needs 129.5 KB > the GB10's
~99 KB block cap (cudaFuncSetAttribute returns invalid argument —
probe-caught as a SILENT no-op: the kernel just doesn't launch and the
bench reports 0.001 ms). cp.async double-buffering is out for the same
reason (a second 32 KB KV buffer puts the block over the cap).

**Gate.** d == 128 only (the perf shape's width; the fragment staging
assumes 128-wide rows). Every other shape delegates to the materialized
pipeline, renamed `ca_cuda_core_solve` and factored per the family
dispatch pattern; sm_90/sm_100 route every shape there (mma.sync tf32
PTX is ptxas-rejected on sm_90; no H100/B200 on this box).

**Verification.** Kernel probes vs the double reference: 0 bad cells at
M=1/63/64/65/129/256/512/1023/1024 (worst err/bar 1e-4). Harness
10/10 PASS (both examples, M=1..5, d=128 partials, M=256 d=64, and the
M=5000 d=128 perf shape with 12 sampled rows spanning the causal
triangle). `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
`tests/run_exercise.sh`: cuda PASS, triton PASS, pytorch PASS (mojo:
pre-existing platform gap — /tmp/p2env/bin/mojo absent, fails on the
unmodified baseline too).

## Teaching pass (round 21)

- **"Flash loses at single-head" was measured against the WRONG flash.**
  The 32.7 ms warp-per-row flash has a 1:1 row-to-prefix relationship —
  no amortization. A 64-row-block mma flash amortizes each staged K/V
  tile across 64 rows and puts both GEMMs on tensor cores: 1.836 ms,
  2.2x under the warp-flash, 16% under the materialized pipeline that
  had been shipped as the answer. When a design conclusion is quoted
  across rounds, re-check WHICH variant of the losing design it was
  measured against.
- **The materialized-score pipeline hides half its GEMM on CUDA cores.**
  Tensorizing QK but not PV (because PV's softmax weights made it look
  unfusable) left the larger GEMM on the regblock. The online-softmax
  rescale trick makes PV a plain GEMM per tile — fusable, tensorizable.
- **A silent cudaFuncSetAttribute failure reads as a 3000x speedup.**
  The 128-row variant "ran" in 0.001 ms because the attribute request
  (129.5 KB > cap) failed and the kernel never launched; the bench
  measured nothing. Check the ATTRIBUTE return code, not just the launch.
- **Softmax row-parallelism transfers within the family**: the MHA
  8-lane xor-tree split (uniform shuffles, only exp/store row-gated) is
  what unlocked 1.982 → 1.836 here — the same lever documented for
  spec-tree and llama-block, now measured a third time.
