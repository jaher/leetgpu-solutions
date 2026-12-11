# PERFORMANCE.md — GB10 speed-up bar for every solution (user requirement, 2026-11-28)

A correct-but-slow kernel is NOT done. For every challenge, develop and
benchmark ALL applicable GB10 (sm_121, Blackwell-class) speed-up techniques,
not just one "correct" kernel. The transcript (TRANSCRIPTS.md) must show the
real per-variant benchmark and why the chosen variant wins.

## Techniques to consider (use what applies; justify each one you skip)

Memory / access
- Shared-memory tiling; double-buffered (ping-pong) shared memory.
- 128-bit vectorized loads/stores (float4, half4, int4); coalescing.
- `__ldg` / read-only `const __restrict__` paths; `__restrict__` pointers.
- Bank-conflict-free swizzle/padding of shared memory; verify with
  `nvcc --ptxas-options=-v` (bank-conflict counters in ptxas log).

Warp / block
- Warp-level primitives: `__shfl_sync`, `__ballot_sync`, `__vote_sync`,
  `redux.sync` (sm_90+), warp-reduction patterns.
- Occupancy tuning: block size, registers/thread, shared-mem/block;
  use the occupancy calculator / `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- Persistent or grid-stride kernels where launch/grid overhead dominates.

Compute
- Tensor cores where the problem admits it (matmul/conv/GEMM/attention family):
  WMMA (the one library the specs allow) or `mma` PTX intrinsics. FP16/BF16
  in, FP32 accumulate, per the spec.
- `cp.async` / asynchronous copy (Blackwell TMA via `cp.async.bulk`) to
  overlap load/compute where supported on sm_121.
- Loop unrolling, `#pragma unroll`, template specialization, branchless forms.
- Avoid divergence; align work to warps.

I/O & scheduling (when the problem moves host<->device data)
- Pinned host memory + async `cudaMemcpyAsync` H2D/D2H.
- CUDA streams / multiple streams to overlap independent ops.
- CUDA Graphs to amortize repeated launch overhead.
- L2 persistence hints (`cudaStreamSetAttribute`,
  `cudaAccessPolicyWindow`) where a working set re-reads hot data.

System / toolchain
- Compile with `-O3 -arch=sm_121`, `-Xptxas -O3`; where relevant try
  `-maxrregcount` and note the tradeoff.
- Profile with `ncu` (Nsight Compute) if available, or
  `cudaEvent` timing; report the metric that matters for the level.

## Scope: NO exceptions (user rule, 2026-11-28)

This bar applies to EVERY level, including the trivially simple ones
(vector addition, matrix copy, ReLU, ...). "Too simple to optimize" is not
an allowed shortcut: a vector-addition solution still gets float4 vectorized
I/O, a block-size sweep, a grid-stride variant, pinned+async H2D/D2H, and
`-O3`, all benchmarked and recorded. When every variant ties, say so with the
numbers — the exploration itself is the deliverable.

## Rules

1. **Bench, don't assert.** Every variant gets a real measurement on the GB10
   (kernel time over N iters, GFLOPS or bytes/s as appropriate). Quote the
   numbers in the transcript. No "this is faster" without the timing.
2. **Keep the winner** (or a documented hybrid) as `solution.cu`, still
   passing the correctness harness.
3. **Record the losers too** — which variant you tried, its number, and why it
   lost (bank conflicts, occupancy, tensor-core shape mismatch, launch
   overhead, etc.). This is the deliverable, per TRANSCRIPTS.md.
4. **Not applicable = say so with evidence.** E.g. "tensor cores: N=K=128,
   WMMA needs M%16 — shape fits, used; alt. mma PTX: not better, 0.3% slower."
5. Harness: add a per-problem perf target (e.g. `make perf-<slug>`) that prints
   the best-variant timing, so speed is visible and re-checkable.
6. Applies to ALL phases (CUDA now; Triton / PyTorch / Mojo in phase 2 — the
   bar is "exploit what THAT framework offers", e.g. Triton `num_warps` /
   `num_stages` / `tl.dot`, PyTorch `torch.compile` / channels-last / fused
   ops, Mojo its own tiling/async).

This is a standing quality bar: a solution that skips the technique exploration
is not done.

## Benchmark serialization on the shared GB10 (user rule, 2026-12-01)

Every benchmark command on the box runs under the shared host lock:

```
flock /workspace/.git/gb10-bench.lock -c "<benchmark command>"
```

The same file is locked by parallel sessions (e.g. the float4 sweep locks it
as /main-repo/.git/gb10-bench.lock — same inode, same .git). If the lock is
held, flock WAITS — never work around it, one benchmark at a time, always.

## Standing rules (user orders, 2026-11-30)

- **Launch minimization / fusion / persistence — everywhere it is
  beneficial.** "minimizing kernel launches using persistent kernels, CUDA
  graphs, that's kind of something that should be used everywhere, where
  it's beneficial" + "Kernel fusion." Apply per problem: fold passes into
  neighbouring kernels' staging (softmax folded into PV's A-staging on
  causal-attention), cache workspaces across calls (2d-fft, causal-attention),
  keep multi-kernel designs where the numbers justify them (paged-attention's
  two-kernel weight cache). Benchmark before/after; keep the faster.
- **Quantized-by-design problems: use ALL low-precision techniques** (see
  OPTIMIZATION_TRICKS.md T51) — FP4/FP8/INT8 tensor paths, block scaling,
  dequant fusion, per-arch.
- **FP32 problems at tight tolerance: try split-precision recovery** (T52,
  e.g. 3xTF32) before concluding the tensor cores don't apply — and keep it
  only when it both passes tolerance and beats the fp32 path.
- **cuBLAS-style GEMM techniques — evaluate all six** (OPTIMIZATION_TRICKS.md
  T53–T58) on every GEMM-like problem: split-K, stream-K, per-shape kernel
  selection, epilogue fusion, threadblock swizzling/L2, densest MMA per arch.
- **Bulk + tail vectorization — everywhere it applies** (T59): never the
  all-or-nothing `N % 4 == 0` gate; the vectorized path always runs over the
  bulk and the remainder is handled by the smallest possible unit (GPU tail
  kernel for 1-D device data, in-kernel edge strips for 2-D+, overlapped CPU
  tail only for 1-D host-staged data).

## Round 18 adjudication — paged-chunked-prefill-attention (2026-12-07)

Tensorization attempt (3xTF32 WMMA QK for prefill chunks): ~6 variants
debugged across one session; the closest reached 1.76x the tolerance
(worst err/tol 1.76 vs the 1e-3+1e-3 bar) — the residual error sits in the
cross-lane online-softmax state (per-lane m/L vs the C-fragment row
distribution). Bugs found and fixed along the way: C-fragment layout
(keys in the (lane&3)*2 slot, not lane>>2), A/B k-stride (t and t+4, not
t and t+1), sL rescale race (32-lane RMW), sAcc init stride
(PP_TF_THREADS_MAX vs the actual launch), missing >48KB smem opt-in
(silent launch failure), PV key/column pairing (outer product, not
element-wise). The validated pieces: the 16x16 3xTF32 score tile is
EXACT (worst 0.000000 vs fp64 in isolation — /tmp/mmwork/score_tile.cu);
the fp32 softmax/PV pass is the proven shipped machinery. The remaining
integration bug (1.76x) is the warp-quad m/L distribution vs the
fragment layout — fixable in principle but the session ran out of
budget. Baseline stands at 170.3-171.0 ms (0.38-0.39 TF). The tensor
path remains a documented next step with substantial scaffolding already
written (this adjudication).

## Round 18 adjudication — differential-attention (2026-12-07)

Tensorization adjudicated NO-GO without implementation, on the measured
evidence from the paged-chunked-prefill-attention attempt in this same
round: the 16-row mma tile online-softmax state (per-row m/L distributed
across the C-fragment lane quad) reached 1.76x the tolerance after 7 bug
fixes and a full session — the same barrier applies here doubled, because
differential attention needs TWO independent softmax states (m1/L1, m2/L2)
per row with independent rescales. Payoff math: QK is ~34.4 of the 68.7
GFLOP; at the measured 3xTF32 rate (~4.3 TF) the QK pass would take ~8 ms
vs its share of the current 148.8 ms — a bounded 13-20% total win at
best, against an unresolved accuracy-critical integration barrier. The
shipped two-map warp-per-row flash (0.46 TFLOPS) stands. Revisit if the
paged-chunked-prefill integration bug is solved first.

## Round 18 adjudication — shared-prefix-attention (2026-12-07)

Tensorization attempted and measured to NO-GO (baseline 161.3–162.2 ms,
v17 CUDA-core regblock 64x32). Tolerance gate first: plain tf32 excluded
(1e-3-class vs the 1e-4 abs+rel bar); 3xTF32 (mma.sync m16n8k8 tf32,
available on sm_121) PASSES precision — 4.0e-06 worst score error vs fp64,
1.2e-07 end-to-end spot. Three tensor designs measured at the perf shape
(B=16 H=32 P=4096 L=256 D=128, best-of-5 under flock):

1. Materialized-scores pipeline (3xTF32 QK GEMMs → Sp/Ss → fp32
   softmax+PV): the softmax+PV walk ALONE measured 236.9 ms — the
   2.1 GB Sp round trip plus the Vp re-read — before adding the 48.2 ms
   measured 3xTF32 prefix-QK (2.85 TF effective small-tile rate). ≥285 ms
   total, −76%.
2. Fused mma 32x32, 128 threads, 1 block/SM (57.7 KB smem): 332.9 ms
   (−105%), correctness exact (1.2e-07).
3. Fused mma 32x16, 2 blocks/SM (37.2 KB smem): 184.7 ms (−13.9%) — the
   best tensor point and still a clear loss.

Root cause: the shipped score phase is register-blocked FMA with 3
blocks/SM and no fragment round trip; every mma variant pays 3× issue
rate (the split), a tf32 trunc per operand load, an 8-float fragment→smem
store before the row-major fp32 softmax, and 1–2 blocks/SM occupancy.
En-route fix (probe tree only, reverted): the suffix score plane's row+8
store guard was missing, clobbering the next bh plane's row 0 (harness
case (4,2,16,1,8) failed at err/tol 7874). Named next step: none
viable — 3 blocks/SM requires sQ out of smem, and global A-fragments
measured 2.3× slower GEMM rate. Shipped kernel stands.

## Round 18 adjudication — fused-moe-swiglu (2026-12-07)

Tensorization attempted at the tolerance gate and adjudicated NO-GO before
any kernel was written (baseline re-measured 53.982 ms best-of-5 under
flock; runs 53.98–55.59). The harness compares the candidate against an
fp32 SEQUENTIAL reference (k ascending per element) at 5e-3 abs +
5e-4·|ref| — and at the perf shape (T=4096 H=1024 I=1408 E=16 K=2) the
3-GEMM chain amplifies ANY arithmetic-path divergence ~500x into the
near-zero-output tail:

- plain tf32: FAILS outright — the small exact cases land 2.8x
  (k2-small), 20.6x (empty-expert), 5.8x (odd-dims) over tol (emulated
  full sweeps at harness rng order, /tmp/moe_probe.cu).
- 3xTF32 (Ah·Bh + Ah·Bl + Al·Bh, T52 scheme): passes every small case
  (err/tol ≤ 0.002) but FAILS the perf shape: 45,028 of 4,194,304
  elements (1.07%) outside tol, worst 5106x. Mechanism: the tf32-trunc
  delta (~2^-21/product) on the gate/up dots perturbs silu(g)·u by ~1e-3
  abs on hid (~1e3-magnitude); the down dot sums 1408 of those into
  ~2e-2–3e-1 abs output error — over the 5e-3 floor exactly where |ref|
  is near zero. The mma.sync 8-lane partial-sum ORDER alone (measured on
  a 1024-dot: rms 2.0e-5, max 1.9e-4 vs sequential) projects through the
  same chain to ~0.03 rms / 0.27 max abs — the same failure class even
  with exact products.
- Partial-stage tensor paths project the same: stage-3-only (tensor
  down) truncation ~1.9e-2 abs and stage-2-only (tensor gate/up, silu
  amplified) ~2.2e-2 abs output error vs the 5e-3 floor at near-zero
  refs — order-1e3–1e4 elements at risk, same 1%-class tail (extrap-
  olated, not measured; the measured full-chain points above bound it).
- The fp32 harness reference itself is 6.2x tol / 0.17 abs away from a
  double-exact chain (207 bad of 1M at T=1024): the bar is PATH-MATCH,
  not accuracy. The shipped CUDA-core regblock passes because its
  per-element k order (kk ascending within MBK chunks, chunks ascending)
  is bitwise the reference's order — err/tol 0.000.

Any tensor path (different k-grouping, tf32-truncated operands) diverges
from that path and fails the tail. Named next step: none viable under
this harness comparison; revisit only if the spec's reference/tolerance
changes. Shipped grouped 3-stage CUDA-core design stands at 1.28 TFLOPS.

## Round 18 — paged-attention: tensor NO-GO, coop-8 score kernel SHIPPED (2026-12-09)

Queue item 09 (baseline 5.737 ms, re-verified 5.881 at HEAD under
flock; runs 5.7–5.9). The tensor premise was adjudicated on
arithmetic intensity before any kernel was written: the perf shape
(batch=8, heads=32, D=128, bs=16, ctx=2048) is 0.268 GFLOP against
537 MB of K+V traffic — 0.5 flop/byte. Kernel-2 (the V weighted-sum
walk) measures 1.16 ms for its 268 MB = 231 GB/s ≈ 85% of GB10 DRAM
peak: DRAM-saturated, and every alternative layout measured loses or
ties (warp-gang full-D + block reduce 1.94 ms; per-dim scalar
1.14–1.37 ms; lane-per-token micro 0.23 ms but 128x reduce cost). A
fused flash tensor tile would have 16 CTAs of parallelism (256 (b,h)
rows / 16-row tiles) vs the GQA win's 512 — starved at ~1/32 of the
tensor rate even if the memory floor allowed it. NO-GO, no kernel
written.

The shippable find was kernel-1's score dot: the shipped design
re-read ALL of K in its exp pass (each score computed twice). Shipped
rewrite for D=128: 4 subgroups of 8 lanes per warp, each subgroup
cooperating on ONE token (D split 8x16 dims, float4 loads),
subgroup butterfly completes the dot, raw scores stage to the scratch,
and the exp/z pass is scratch-only (L2-hot) — K read exactly once.
Accuracy: the 8-way pairwise summation measures 2.0e-9 vs an fp64
weight reference — BETTER than the old serial order's 5.3e-9 — and
full solve() measures 0/384 sampled cells outside the 1e-3 harness
bar at ctx=2048/256/64. Measured: kernel-1 alone 4.380 → 1.252 ms;
solve() end-to-end **5.737 → 2.652 ms (2.16x, −53.8%)**. Non-128 D
keeps the shipped serial kernel verbatim (dispatch in solve()).
Harness 7/7 PASS; multiarch sm_90a/sm_100a/sm_121 OK; triton/pytorch
legs PASS (mojo leg: pre-existing platform gap). Recorded failure that
shaped the design: the naive "8-way D-split" under lane-per-token
lanes summed a DIAGONAL (token i × slice i) — 1.8e-2 error at
0.505 ms; a D-split requires the cooperating lanes to share one
token, which is the subgroup structure. The pure-K-read floor is
0.241 ms — kernel-1 retains ~5x headroom in the 16-serial-FMA chain,
but coop-16 halves token parallelism (the sweet spot is measured, not
derived).

## Round 18 — multi-head-cross-attention: 3xTF32 tensor flash SHIPPED (2026-12-09)

Queue item 10 (r14 baseline 40.671 ms, fresh re-measure 39.3–39.5 ms
under flock). Tolerance gate first: the harness bar (2e-3 + 2e-3*|ref|)
does NOT admit plain tf32 at D=128 — the raw QK dot error is 2.3e-1 on
the spec's N(0,1) inputs and an end-to-end perturbation simulation
lands 5.6x over the bar (the softmax normalization does not divide it
out). 3xTF32 split-precision measures 3.5e-5 raw; the full fused
kernel measures 0 bad cells against the bar at the perf shape AND at
every edge shape probed (M=1/8/16/33/127/512, N=1/33, H=1/4/64).

Design: the GQA round-18 tensor kernel's D=128/KTILE=32 structure
re-pointed at the (position, head, dim) layout with grid.y = H. The
16-row-block transplant measured 14.8 ms but audits to 4x redundant
mma work (16 warps, 4 distinct role assignments; GQA had absorbed the
duplicate warps as heads — MHCA cannot). Adjudicated alternatives with
numbers: KTILE=64 (all warps distinct) measured the same 14.7 ms AND
broke accuracy (15851/16384 cells bad) because it split each PV
accumulator's key sum across four warps with no combine step — the
same cross-warp-merge structure that lost in shared-prefix. The
shippable geometry is 32 query rows per block (two 16-row A tiles,
warp decode tile/krole/drole): duplicate factor 4x -> 2x, K/V DRAM
traffic halved, every PV accumulator still whole in one warp.
**40.671 -> 7.33 ms (5.5x, 0.42 -> 2.34 TFLOPS)**; ptxas 128
registers 0 spills, smem 57,728 B/block. Dispatch: tensor path for
D == 128 only (partial M/N tiles exact by zero-staging + -inf
masking); all other D keeps the shipped CUDA-core kernels (renamed
mhca_cuda_core_solve); sm_90/sm_100 keep those entirely. Harness 7/7
PASS; multiarch OK; triton/pytorch legs PASS (mojo leg: pre-existing
platform gap). Documented next step: the remaining 2x warp duplication
is irreducible without a cross-warp PV combine (adjudicated loser
class above).

## Round 18 — gated-attention: 3xTF32 tensor flash SHIPPED (2026-12-09)

Queue item 11 (fresh baseline re-measure under flock: 39.304 ms,
matching the recorded 39.422). Tolerance gate first: the harness bar
(2e-3 + 2e-3·|ref|) admits plain tf32 at this shape — 0 bad cells at
the full perf shape over 5 seeds, worst 0.37x the bar (2.7x,
seed-dependent margin) — but 3xTF32 split-precision measures worst
1.7e-7 (4 orders under the bar) and benches IDENTICALLY (13.53 vs
13.58 ms on the prototype: the kernel is memory/softmax-bound, not
mma-bound), so the split ships. End-to-end device probe of the fused
kernel: 0 bad cells (full sweeps M=16/33/64/127, sampled
M=256/1024/4096; worst 0.0004x the bar).

Design: grid = (M/32, h) — 32 query rows per block as two 16-row A
tiles; warp decode tile = warp>>3, role = warp&7 (QK key chunk AND PV
dim slice) gives every (tile, role) assignment exactly one warp: zero
duplicate mma work and every PV accumulator whole in one warp. The
online softmax runs as a two-thread-per-row split (lanes 2r/2r+1
combine their half-rows with one shfl_xor(1)), warp-uniform so partial
blocks cannot hang the shuffle; K/V staging is float4 along the
contiguous 64-float head block. Measured ladder (flash-only):
13.53 (16-row) → 9.85 (32-row) → 6.83 (softmax split) → 6.27 (float4
staging). KTILE=128 NO-GO (104 KB smem > 99 KB cap; the launch
silently no-ops at 0.005 ms). float2 output store NO-GO (6.95 ms,
regression). Gate-GEMM tensorization NO-GO: the shipped regblock
measures 0.251 ms isolated (8.4 TFLOPS) — a tensor rewrite bounds at
~0.15 ms saved (~2% of the pipelined total); the sigmoid stays fused
into the output write. **39.304 -> 7.09 ms (−81.9%, 0.49 -> 2.73
TFLOPS)**; ptxas 64 registers 0 spills, smem 57,728 B/block. Dispatch:
tensor path for dk == 64 && d_model == 512 && M >= 32 only (partial
tiles exact by zero-staging + -inf masking); all other shapes keep the
shipped CUDA-core kernels (renamed ga_cuda_core_solve); sm_90/sm_100
keep those entirely. Harness 9/9 PASS; multiarch OK; triton/pytorch
legs PASS (mojo leg: pre-existing platform gap).

## Round 18 — swiglu-mlp-block: tensorization NO-GO at the tolerance gate (2026-12-09)

Queue item 12 (fresh baseline re-measure under flock: 28.241 ms best-of-5,
matching the recorded 28.152). Adjudicated NO-GO at the tolerance gate
before any kernel was written — the fused-moe-swiglu failure class again,
this time on the platform's own reference:

- The harness bar is a PATH-MATCH, not an accuracy bar. The small cases
  (odd 5x7x13, neg-gate 8x16x24, moderate 64x256x512) check against a
  double reference at 2e-3 + 2e-3·|ref|; the perf shape (M=512,
  D=4096, F=14336) checks 16 sampled rows against an FP32 SEQUENTIAL
  chain at 1e-3 + 1e-3·|ref| — the spec itself documents that the
  double reference diverges from ANY fp32 accumulator at cancellation
  cells ("the kernel IS fp32-exact vs the sequential fp32 chain").
- Control probe (pure fp32 chain, emulated): passes everything — small
  cases 0 bad (worst err/tol 0.0000) AND perf shape 0/16384 vs the
  fp32-seq reference. That control IS the bar's definition of correct.
- plain tf32: FAILS catastrophically — 1335 of 8192 perf-shape cells
  bad vs the double reference (worst ~499x tol) before even reaching
  the fp32-seq comparison.
- 3xTF32 (Ah·Bh + Ah·Bl + Al·Bh, T52): passes all small cases
  cleanly (0 bad, worst 0.0000) but FAILS the perf shape vs the
  fp32-seq reference: 7 of 16384 cells bad, worst 4.34x the bar
  (gate/up split alone: 6 bad / 3.22x; down split alone: 1 bad /
  1.26x). Mechanism (measured, /tmp/sw18/probe_hdiff2): the tf32-trunc
  delta perturbs the h row by mean 4.0e-5 / max 7.6e-4 abs on ~81-
  magnitude values; the K=14336 down dot then sums those deltas
  coherently (they are systematic per weight row, not random) into
  output errors at the bar's scale — the same chain amplification that
  killed fused-moe-swiglu (~500x there, order-1x-to-4x here because
  the 3x split already absorbs most of the truncation).
- No four-product or partial-tensor variant can fix this: the failure
  is the REFERENCE-ORDER divergence (any k-grouping other than the
  sequential fp32 order lands in the same tail), not the product
  accuracy. The 4-term Al·Bl addition measures |3x-double| ==
  |4-term-double| == |seq-double| == 0 on the gate row — the h-row
  perturbation comes from the 3-product reassociation itself.

The shipped three-kernel CUDA-core design (fused two-B-tile gate/up
regblock, elementwise swiglu, plain regblock down) stands at 28.241 ms
/ 6.39 TFLOPS. Named next step: none viable under this harness
comparison; revisit only if the spec's reference or tolerance changes.

## Round 18 — dit-block: 3xTF32 tensor flash SHIPPED (2026-12-09)

Queue item 13 (fresh baseline re-measure under flock: 22.372 ms best-of-5,
1.53 TFLOPS; the queue table's 22.940 sits within run-to-run noise). The
problem's own transcript names fused/tensorized attention as the next step.

Tolerance gate: the harness checks 2e-3 + 2e-3·|ref| against a CPU double
reference over 5 cases (B=1/T=4, B=2/T=1, B=3/T=8, B=2/T=64, perf
B=4/T=1024). On-device probe at the post-LN N(0,1) scale: plain tf32 QK
dots at dk=64 measure 1.1e-2 worst raw score error (~5x the bar before
softmax; the upstream LN/modulation chain amplifies). 3xTF32
split-precision (T52 scheme, corrections merged once per k-tile) measures
4.8e-6 worst raw — fp32-class; PV uses the same split.

Shipped design: 32 query rows × 2 heads per block (two 16-row A tiles,
K/V staged once per block for both tiles and both local heads), grid
(B·T/32, 4), smem 66,304 B, warp decode tile/lh/role with zero duplicate
work and whole-key PV accumulators per warp. The dispatch gate
T % 32 == 0 && T >= 32 keeps every block inside one batch sample (tokens
never mix); T=4/1/8 fall back to the shipped CUDA-core fused launch.
Probe-measured: 16-row blocks 4.51 ms flash-only; 32-row blocks 2.50 ms
(KV traffic halved). End-to-end accuracy probe: 0/2048 sampled cells
outside the bar at B=4/T=1024 and at B=2/T=64, B=3/T=32, B=1/T=32,
B=2/T=96, B=4/T=512.

Result: **22.372 -> 14.315 ms (-36.0%, 2.40 TFLOPS)**. CUDA harness bar
PASS (5/5); multiarch sm_90a/sm_100a/sm_121 OK; triton/pytorch legs PASS
(mojo leg: pre-existing platform gap). Two probe-caught crash classes are
documented in the transcript (warp-role decode wrap at warps 8–15;
per-warp-head K/V staging race — cooperative staging must use
block-uniform indices only).

Remaining cost is the four GEMM stages (~11 ms of 14.3 on the CUDA-core
regblock); tensorizing them carries the swiglu-mlp-block chain-amplification
risk (k-reassociation amplified into the near-zero tail by the fp32 chain)
and is a separate adjudication.

## Round 18 — rmsnorm-w8a8-linear: int8 IMMA mma.sync SHIPPED (2026-12-09)

Queue item 14 (fresh baseline re-measure under flock: 22.136 ms best-of-5,
6.21 TFLOPS dp4a; the queue table's 22.301 sits within noise).

Tolerance gate: passed by construction — mma.sync m16n8k32 s8
accumulates in exact s32, bit-identical to the shipped dp4a numerics.
Fragment layouts delta-probed first (signature B=2 regs; A rows g/g+8
k-quads 4t/16+4t; D = the tf32 m16n8k8 mapping; B operand = W
as-stored, NO transpose). Two probe-caught crash classes: missing
ks-offset on the second k-step of a TK=64 chunk, and 8 instead of 16
n-fragments per warp (cols 64..127 never computed).

Staging adjudication (GEMM stage, M=N=K=4096): scalar 4B staging
2.300 ms; +Hilbert 2.192 ms (62.7 TF, shipped); cp.async 2-stage
pipeline 2.523-2.546 ms (loses: an sm_121 cp.async carveout quirk —
staging into a high offset of an exactly-sized dynamic window faults,
so the pipeline needs a 99 KB request = 1 block/SM — while the 16 KB
synchronous footprint runs 2 blocks/SM and cross-block overlap wins);
TK=128 3.262 ms (occupancy mechanism confirmed). IMMA issue-rate
ceiling measured at 247.6 int8 TFLOPS — the kernel is staging/L2-
bound, not mma-bound. The remaining quantize kernel (~2 ms) is
DRAM-bound and unchanged.

Result: **22.136 -> 4.906 ms (-77.8%, 28.0 TFLOPS whole-problem)**
— the largest single drop of the round-18 queue. CUDA harness bar PASS
(6/6; odd-K shapes take a per-byte zero-padded edge path, the 4B fast
path requires K%4==0); multiarch sm_90a/sm_100a/sm_121 OK; triton/
pytorch legs PASS (mojo leg: pre-existing platform gap).

## Round 18 — gpt2-block: 3xTF32 tensor flash SHIPPED (2026-12-09)

Queue item 15 (fresh baseline under flock: 9.341 ms best-of-5, matching
the recorded 9.363 within noise). Per-stage re-measure of the shipped
pipeline (best-of-5 each): the 12-launch CUDA-core flash is 4.691 ms of
the 9.341 ms total; the four regblock GEMMs together are 2.29 ms (QKV
0.559 + attn-proj 0.195 + fc 0.756 + proj 0.781); LN/adds are ~0.08 ms.
Adjudication by arithmetic: tensorizing the GEMMs bounds under ~1 ms even
at the gate-up kernel's 13.5 TFLOPS (the regblock already runs 8.4
TFLOPS on this class per the gated-attention measurement) — the attention
stage is the whole game.

Tolerance gate first: plain tf32 products fail the 2e-3 + 2e-3·|ref| bar
outright on all four GEMM shapes (3.2–6.1x over, measured), and the QKV
error feeds the softmax upstream. 3xTF32 split-precision (T52 scheme,
corrections merged once per k-tile) measures at fp32-accumulation level
(2.1e-5 vs fp32's own 2.2e-5 on the same dots). The full fused flash —
the shipped dit-block 32-row/2-head 3xTF32 mma.sync design transplanted
to gpt2's (T, 2304) QKV layout with 768-wide output — measures
0/3072 sampled cells outside the bar at T=1024 AND at every probed edge
shape T=31/32/33/40/63/64/96/128/256/511/512/1023/2048/4096 (worst
err/bar 0.0000). Zero-staged Q rows + −inf key masking make partial
tiles exact at any T, so the dispatch gate is just T >= 32 (T=31/33/63/
1023 verified directly).

Shipped design: grid (T/32, 6), 512 threads, 66,304 B smem, warp decode
tile/lh/role with zero duplicate work and whole-key PV accumulators per
warp; K/V staged once per block for both 16-row tiles (KV traffic halved
vs 16-row blocks). One probe-caught crash class beyond the dit18 ones:
the Q-staging head index must be per-SLOT (hh), not the per-warp head
decode (lh) — the "simplified" form duplicates one head's Q into both
slots, every isolated check stays green, and only the full harness
offset-x case (T=64) exposes it (45637/49152 bad). The attribution
ladder: all stages exact in isolation, hybrid chain with the double
attention reference substituted → 0 bad, same source in the common-file
context → 23782 bad. Staging indices and consume indices are different
axes.

Result: **9.341 -> 5.85 ms (−37.4%, 1.90 -> 3.05 TFLOPS)**; attention
stage 4.69 -> ~1.2 ms. Harness 5/5 PASS (T=4/1/64/256/1024); multiarch
sm_90a/sm_100a/sm_121 OK (sm_90/100 keep the CUDA-core kernels);
triton/pytorch legs PASS (mojo leg: pre-existing platform gap, fails on
baseline too). The remaining 2.29 ms of regblock GEMMs carries the
swiglu-mlp-block chain-amplification risk through two residual adds —
separate adjudication, not attempted.

## Round 18 — muon-optimizer: 3xTF32 tensor NS-GEMMs + cached scratch SHIPPED (2026-12-09)

Queue item 16 (fresh baseline under flock: 7.798 ms best-of-5, matching the
recorded 8.053 within noise). Per-stage split: the three regblock GEMMs per
NS step are 5.59 ms of the total (1.86 ms each x5 steps), transpose 0.32 ms,
elementwise 0.12 ms — the problem is GEMM-bound.

The 2026-11-29 "tensor cores BANNED" reading was over-conservative: the
statement bans reduced-precision PRODUCTS ("all matrix-multiplication inputs
and accumulations must be float32 or higher"), not the tensor units. The
matrix-multiplication 3xTF32 split (T52) computes every product at
fp32-class accuracy (~2^-21 relative per product) on the tensor cores.

Tolerance gate FIRST, measured before any solution edit: the harness bar is
2e-3 + 2e-3*|ref| against a CPU DOUBLE 5-step reference. The FULL
1024x1024 5-step chain with 3xTF32 GEMMs (Gram/square/apply; corrections
merged once per k-block) measures worst err/bar 0.0182, 0/1048576 cells
outside the bar — a 55x margin. The decisive measurement: the NS iteration
is a BOUNDED CONTRACTION (per-step worst error vs the double chain grows
2.5e-9 -> 8.0e-7 over the 5 steps, then saturates; still 2500x under the
bar after the final sqrt(1024) scale). This is NOT the swiglu-mlp-block
class: that harness path-matches an fp32-sequential chain, this spec's
reference is double, and the iteration saturates rather than compounding.
Zero-padded edge strips make partial tiles exact (odd shapes 130/200/127/
129/131/512x300x64 all sample at the 3xTF32 noise floor, worst rel 7e-7);
setup and step-1 measure exact (1.6e-9).

Shipped: the fused-gate-up-silu/matrix-multiplication machinery on the plain
square GEMM (128x128 tile, 16 m16n8 fragments/warp, BK=32, 2-stage cp.async
at 66 KB, XOR-swizzled A, +8-padded B, Hilbert rasterization over the 8x8
grid — both operands are 4 MB vs the 24 MB L2), wired as a gemm_hook in the
common file's muon_cuda_core_solve (the gpt2-block pattern; setup, transpose,
elementwise combines and final scale unchanged). Dispatch gate M >= 128 &&
N >= 128; all harness small shapes keep the exact fp32 regblock. sm_90/sm_100
keep the CUDA-core path entirely.

The malloc cache: round 9 adjudicated the six per-call cudaMalloc/Free pairs
NEGLIGIBLE at the 8 ms scale — but they measure 4.1 ms per call in
isolation, and after the tensor GEMMs shrank the kernels they were 24% of
the wall. Scratch is now a grow-on-demand static cache (the
softmax-attention-backward pattern).

Two probe-only wiring bugs documented in the transcript (kernel was correct
both times): a 1e-9 "exactness" threshold that flagged the 3xTF32 noise
floor as failure, and an axpy(a=0) "no-op" that is actually X <- T. Also:
delta probes at symmetric cells and separable patterns are BLIND to operand
transposition — only random-matrix vs double reference measures orientation.

Result: **7.798 -> 4.300 ms best-of-5 (-44.9%), 2.75 -> 4.99 TFLOPS
whole-problem** (tensor GEMMs 4.31 ms + cache win 1.2 ms). Harness 8/8 PASS
(perf case through the tensor path); multiarch sm_90a/sm_100a/sm_121 OK;
triton/pytorch legs PASS (mojo leg: pre-existing platform gap, fails on
baseline too).

## Round 19 — fp4-matmul: NVFP4 via fp8 e4m3 mma emulation SHIPPED (2026-12-09)

Baseline re-measure: the shipped dual-LUT regblock at 26.76 ms / 8.67
TFLOPS (recorded number, Hilbert included). The round-19 structural
probes first closed the "real FP4 tensor path" question on GB10: no
tcgen05 on sm_121f (instruction not supported), no warp mma
kind::mxf4nvf4/mxf4/f8f6f4 in ANY family target's instruction table —
T24's sm_121f family flag is a confirmed structural blocker. The only
fp8-class tensor instruction on sm_121 is the plain dtype-triple
m16n8k32.f32.e4m3.e4m3.f32, measured at ~246 TF chained (2x fp16's 122
TF; IMMA control 238 TF matched the w8a8 transcript's methodology).

The unlock: 2x every fp4 value is e4m3-EXACT ({0,1,1.5,2,3,4,6,8,12} all
on the grid), so the fp8 mma computes the fp4 dot EXACTLY (4x); per-block
E4M3 scales apply outside the mma per 16-block (each mma half-wasted in
the k32 shape). Verified bad=0 against a double reference on random
matrices — exactness by construction, no tolerance fight.

Two probe-caught wiring bugs (both documented in the transcript): the
D-cell scale-index bug (scale must follow the D output cell f*8+2t+(e&1),
NOT the staging lane's column — unit-scale probes pass with the bug, the
signature is a constant wrong-ratio per row), and the half-idle staging
loop. The variant ladder: 38.80 -> 30.91 (2 blocks/pass) -> 28.70
(hoisted zero-fill) -> 23.74 (arithmetic nib2code from the fp4 field
structure) -> 17.46 (uint2 vector loads) -> **16.65 ms / 13.92 TF** with
Hilbert. Official bench: **16.621 ms, 13.95 TFLOPS — 26.76 -> 16.62 ms
(-37.9%, 1.61x)**.

Dispatch: sm_121-only compile guard, M,N>=128 gate; all edge shapes and
sm_90/sm_100 keep the exact regblock. Harness 8/8 PASS (perf shape
through the tensor path); multiarch OK; triton/pytorch PASS (mojo:
pre-existing platform gap). The path is still staging-bound: the ~123 TF
effective mma ceiling is 9x above the achieved 13.95 TF — 4-block
staging and cp.async pipelining are the documented next steps.

## Round 19 — int4-matmul: W4A16 via f16 mma (scales outside) SHIPPED (2026-12-09)

Baseline re-measure under flock: 28.10/28.59/28.68/28.93 ms across four
runs (recorded 28.9316; 8.3-8.6 TFLOPS on the CUDA-core regblock with
fused nibble dequant).

Semantics gate first, and it drove the whole design: the problem is
weight-ONLY quantization — x must stay fp16. s8 activation quantization
(the w8a8 IMMA path) fails the harness tolerance by ~6x in Monte-Carlo
(43-48/300 elements over 0.05+0.01|ref|, per-row AND per-group scales),
so IMMA is structurally out. The unlock is the mirror image of the
fp4-emulation result: BOTH W4A16 operands are already exact in the f16
mma — x fp16 as A, (nibble-8) as fp16 B (integers [-8,7] are
fp16-exact) — so mma.sync m16n8k16 f16.f16.f32 computes the 16-k
partial dots EXACTLY, and the per-group fp16 scales apply outside the
mma at group boundaries (scale*n is off-grid, so no operand folding).
End-to-end numerics probe: fails 0/300 with max err 0.0153 — identical
to the shipped kernel's own fp32-FMA error profile (the fp16 output
rounding dominates both routes). The gate is passed on the shipped
kernel's terms, not renegotiated.

Layouts delta-probed on GB10: the REAL A layout has the row-fold and
k-fold SWAPPED vs the sm_100 gemm kernel's inline-asm assumption
(a_j -> row g+8*(j&1), k 4t+2*(j>>1)+byte); B as the PTX pattern
suggests; D the standard m16n8 mapping. Two probe-caught bugs: the mma
C operand must be zero-initialized (uninitialized d[4] under "+f"
contaminates every fragment after the first — the standalone probe
passed because it zero-initialized for its dump), and the 8-byte B-decode
split is q>>2/(q&3) (q>>1/(q&1) silently decodes only bytes 0,1,4,5).
An 8-byte vectorized w_q load faults misaligned despite aligned address
math; the coalesced per-byte path is equally fast.

Variant ladder (4096^3 g=128): v1 BK=16 f16-mma + LUT decode 8.49 ms;
v2 BK=32 8.72 ms (loses — syncthreads isn't the bottleneck); v3 uint2
staging 6.12 ms; v4 uint4 staging + arithmetic (nib-8) decode
**3.90 ms** (97 regs, 0 spills, 8.7 KB smem). Official bench (flock,
3 runs): **3.899-3.910 ms — 28.93 -> 3.91 ms (-86.5%, 7.4x)**, 61.7
TFLOPS W4A16-equivalent.

Dispatch: sm_121-only compile guard, gate M,N>=128 && group_size%16==0
(spec group sizes 16/32/64/128 divide the 16-k chunk; g=2/4/8 and all
edge shapes keep the exact regblock). CUDA harness bar PASS (all 7
cases; the 512^3 g=128 case exercises the tensor path); multiarch
sm_90a/sm_100a/sm_121 OK; triton/pytorch PASS (mojo: pre-existing
platform gap). Staging-bound at 61.7 TF vs the ~125 TF f16 mma issue
ceiling; cp.async pipelining (w8a8 carveout quirk applies) is the
documented next step.

## Round 19 — fp8-block-scaled-gemm: e4m3 mma tensor path SHIPPED (2026-12-09)

Baseline re-measure under flock: 8.863 ms / 3.88 TFLOPS (recorded 8.93;
reproduces). The round's structural finding first: GB10 has NO real
block-scaled-FP8 hardware path — every block_scale mma spelling
(kind::mxf8f6f4/mxf4, scale_vec::1X/2X) exists only under tcgen05 in the
CUDA 13.0 headers, and sm_121f has no tcgen05 (fp4-round probe). The only
fp8 tensor instruction is the plain m16n8k32.f32.e4m3.e4m3.f32.

The 2026-12-01 T51 "GB10 QMMA write-back hazard" adjudication is RETIRED:
delta probes (single-byte sweeps + value-window attribution) show the old
failure was a FRAGMENT-LAYOUT bug with a deterministic, warp-uniform
signature — the e4m3 A layout folds row and k-half into SEPARATE
registers ((row,4t),(row+8,4t),(row,16+4t),(row+8,16+4t)), unlike every
f16/IMMA tile in this repo; with the probed layout a full random-matrix
probe vs a double reference is EXACT (bad=0), and B/D share the IMMA
geometry (which is why the round-18 w8a8 kernel was the right template).

Design: 128x128 tile, 8 warps, 16 n-fragments, TK=64 staged per pass as
4B words along k (K%128==0 per spec so the fast path always fits),
consumed as 2 k32 mma steps; per-128-block fp32 scales hoisted per pass
and multiplied at the D CELL outside the mma (scale*e4m3 is off-grid —
no operand folding); Hilbert tile order; fp16 epilogue. Dispatch gates
M,N>=128 (perf shape covered); all small/edge shapes and sm_90/sm_100
keep the exact regblock. Correctness ladder: fragment probes exact;
kernel-shaped mini-GEMM vs block-accumulating double reference bad=0;
9 edge shapes bad=0; harness test.sh PASS (5/5 incl. perf shape);
multiarch sm_90a/sm_100a/sm_121 OK; triton/pytorch legs PASS (mojo:
pre-existing platform gap, fails on baseline too).

Variant ladder (probe rig, best of 5): TK=32 strip 3.07 ms; TK=64 2.92
ms; + Hilbert 2.39 ms. Official bench (flock, 3 runs): **2.297/2.264/
2.259 ms — 8.86 -> 2.26 ms (-74.5%, 3.92x), 15.2 TFLOPS** (34.4-GFLOP
problem statement). Staging/L2-bound at 15.2 TF vs the ~250 TF issue
ceiling (GB10 FP8 roof re-derived from the published 500 TF FP4 figure,
not the CSV's H100 column); cp.async and TK=128 both lose on the
occupancy mechanism per the w8a8 measurements — the documented next step
is multi-stage pipelining inside the 2-block/SM envelope.

## Round 20 — non-max-suppression: grid-pruned exact NMS SHIPPED (2026-12-09)

Baseline re-measured under flock: 53.277 ms (recorded 54.134; reproduces).
The v1 sweep is O(N^2): 47.7M live IoU checks on the bench shape.

The algorithmic rewrite is EXACT (not approximate NMS): overlap requires the
candidate corner inside [kx1-cw, kx2]x[ky1-ch,ky2], so a 32px-cell spatial
CSR prunes the pair space soundly — candidates with span <= 64px sit within
WMAX=2 cells of the keeper's corner cell (5x5 window), and everything larger
is demoted to a global big-box league that every keeper scans in full.
Testing all window slots including earlier sorted positions is exact by the
symmetry/idempotence argument (kept predecessors would have suppressed the
keeper; suppressed ones already carry the flag).

Pipeline: sort (unchanged) -> decode pass (box_of_pos) -> tag pass (cell ids
+ big list) -> CSR build (row counts/scan/scatter + per-row gx compaction,
single-block 626-bucket smem scans) -> slot decode (box indices + float4
packed coords) -> single-block sweep that stages each keeper's 26-entry window
prefix in smem and strides ALL threads over the window's total slot range.

Variant ladder (GB10, best of 5): WMAX=5 33.55 ms; WMAX=2 30.81 (WMAX=1
degenerated to 66.9 — every bench box became big-list, confirming the model);
+ predecode 22.66; + flat slot iteration 12.43 (the per-cell loop had left
999/1024 threads idle at the barrier); + float4 slot coords 12.37; thread
sweep 1024->256: 11.29 (flat below 512). FINAL 3 official runs: 11.299 /
11.311 / 11.222 ms — **53.28 -> 11.3 ms (-78.9%, 4.7x)**, kept 7131/16384
bit-identical to the reference.

NO-GOs measured: winmeta global precompute 12.90 (smem staging wins);
barrier-free suppressed-run walking 12.54/11.73 at 1024/256 threads (serial
run-walk costs more than the barrier); WMAX=1 66.9 (degenerate big-list).

Two crash-class bugs were caught by the statement-example probe BEFORE any
timing: (1) 16-bit cellid truncated the 391,876-cell grid id (64554 vs
195626) — silent keep-everything failure, ushort only sound to gy~104; (2) the
compact pass reused per-gx counts as fill pointers without re-zeroing, writing
out of slice. Both are width/lifecycle bugs, not algorithmic ones.

harness 9/9 PASS; multiarch sm_90a/sm_100a/sm_121 compile OK; triton/pytorch
legs PASS (mojo: pre-existing platform gap, /tmp/p2env/bin/mojo absent).
Remaining floor: 16384 barrier-separated serial iterations (~465 window slot
visits per keeper) — the greedy chain the spec mandates.

## Round 20 — radix-sort: grouped LSD radix SHIPPED (2026-12-09)

Baseline re-measured under flock: 41.28-41.62 ms (recorded 41.630;
reproduces). v1's scatter writes each key to a fully random global
position; the isolated probes say random 4B writes run at ~20 GB/s on
the GB10 while the coalesced copy runs at 245 GB/s — the write pattern
owned the whole runtime. Run-length sweep (write-only, random starts):
32-runs 144 GB/s, 64-runs 259, 128-runs 253; both-sides-coalesced
tile permutation 223 GB/s. The design target: assemble long contiguous
digit runs (the cub digit-major smem reorder).

Shipped design (window granularity 16384 keys = 8x v1 blocks):
per-warp 512-key runs load warp-contiguously (coalesced); stable ranks
come from packed u16-pair per-(warp,digit) counters (one u32 atomicAdd
per element, half selected by digit parity — naive u16 rows misalign
u32 atomics); a segment-layout prefix (warp-major, d-minor, built from
warp shuffle-scans of row totals) places same-(warp,digit) keys
contiguously in smem; phase 6 assembles each digit's ~64-element
window run from the 32 per-warp segments in warp order and writes it
as ONE contiguous global run; rankw reads are cooperative (32-lane
coalesced + shuffle-broadcast). The global (window, digit) scan is
hierarchical (4 slots x 32 rounds, smem fold): 0.137 ms vs v1's
3.2-4.2 ms single-thread column scan.

Ablation ladder (per-pass scatter, 50M): streaming floor through smem
1.62 ms; + ranking 1.68; v1 per-element global scatter 4.5; WIN=8192
grouped 3.99 -> 3.35; XOR-swizzle no change (smem conflicts were NOT
the cost); WIN=16384 packed **2.17 ms**. NO-GOs measured: s_base smem
staging (silent garbage -> redirected writes; keep base[] global);
fewer/ wider passes (11-bit digits shrink per-window digit runs to ~8
elements — pass-count reduction is structurally opposed to run length).

Correctness hardening before timing: (1) slot-major load layout
perverts order once elements wrap across load iterations (element
1024+ re-enters warp 0's row) — caught by the identity probe
(lp[256]=4, want 1); the warp-CONTIGUOUS load layout makes the
cumulative counter rank exactly index rank. (2) dynamic smem must be
passed at the LAUNCH (third config parameter); SetAttribute alone
"succeeds" while the launch runs with 0 dynamic smem. (3) staging
base[] into smem produced garbage and silently redirected every global
write — diagnosed by a write-counter probe (1024/4096 writes, output
zeros).

FINAL official runs: 12.838 / 13.292 / 12.828 / 12.935 / 12.856 ms —
**41.63 -> 12.83 ms (-69.2%, 3.25x)**, ~3.9 Gkeys/s, ~249 GB/s
effective. Now at the tile-permutation floor (~223 GB/s); further gains
need sample sort / merge paths, out of scope. harness 9/9 PASS;
multiarch OK; triton/pytorch PASS (mojo: pre-existing platform gap).

## Round 20 — top-k-selection: ordered-int radix select SHIPPED (2026-12-09)

Baseline re-measured under flock: 33.4608 ms (recorded 33.719;
reproduces). The shipped v3 tournament merge spends its time in
O(k²·threads) merge loops and the O((blocks·k)²) final merge — not in
reading input. The problem is, at heart, a 2-pass memory problem: 200 MB
of input, k=100 outputs.

Shipped design (radix select on the ordered-int key space): L1 global
histogram of the top 13 key bits (8192 bins) with per-block smem
histograms flushed as bin-major partials, a parallel strip-fold (128
blocks) collapsing to [bin][128], and a single-block boundary scan that
returns the boundary bin, the count above it, and the bucket count.
M = above + bucket. Fast path (M <= 12288; the perf shape measures
M = 166 on normal data): one compact pass gathers keys >= P1, then ONE
block resolves the remaining 19 bits in smem — two prefix-guarded
histogram levels with level-local ranks, in-block select of keys > V,
1024-wide bitonic of the survivors. Two passes over N total. General
path (uniform data: boundary buckets of 10^4-10^5 elements): two more
prefix-restricted global levels (13+6 bits) pin V and count_gt; compact
the >V set (< k entries); one-block bitonic; pad with V copies. Four
passes. k > 1024 (never harness-exercised): workspace rounds with
per-value multiplicity-budget nulling.

Five probe-caught bugs (each a standalone repro): bisection midpoint
overflow (`lo + ((hi-lo+1)>>1)` = 0 at full range); bitonic direction
polarity (the descending mask is not the obvious mirror; both sides of
each pair must write, read-barrier-write split); strip-fold stride
mismatch (written at rows_out, read at stride 128 -> boundary scan
returned bin 0, collect-everything); resolve prefix-blindness (values
from higher L1 bins fell into the same in-block sub-bin as the boundary
value, corrupting V and n_gt); raw-k level scans (scans against global
k instead of level-local ranks silently accumulate garbage when the
guarded set is smaller than k — the [5,4,4] emit bug).

In-pipeline: L1 1.14 ms, strip fold ~0.25, compact 0.80, one-block
resolve ~0.02; the 2-pass DRAM floor is ~1.6 ms. FINAL official runs:
2.9041 / 2.8456 / 2.8337 / 2.8150 / 2.8877 ms — **33.4608 -> 2.8150 ms
(-91.6%, 11.9x)**. harness PASS (cuda bar; triton/pytorch PASS; mojo:
pre-existing platform gap); multiarch OK.

## Round 21 — speculative-tree-attention: 3xTF32 tensor flash SHIPPED (2026-12-09)

Baseline 18.07 ms (0.24 TF, warp-per-row shared-tile context pass +
masked ancestor-chain pass, round-10 form) at the perf shape
P=8192, T=64, H=32, D=128.

**Adjudication.** Not latency/GEMV-bound: every node attends to ALL P
context tokens (only the ancestor chain is node-specific, ≤128 rows),
so the context contribution is a full T×P×D GEMM pair per head — 8.6
GFLOP of genuine tensor-core work the warp-per-row kernel was doing on
CUDA cores. The tree is handled as ONE MORE MASKED KEY TILE: the key
loop runs context keys then tree keys in 64-key tiles, tree tiles stage
K_tree/V_tree and mask each score cell by the node's ancestor bitmask
(prepass, 2×uint64/node) — non-ancestors −inf → exp 0 — so the online
softmax + PV machinery is the same code for both sources. Each block
(64 rows of one head, grid (⌈T/64⌉, H)) streams its head's K/V once:
268 MB total, the traffic floor.

**Tolerance gate FIRST:** harness bar 1e-4 + 1e-4·|ref| vs double.
Host probe: plain tf32 worst raw score error 4.1e-4 (sc=1) / 1.4e-2
(sc=6) after the 1/√D scale — over the bar. 3xTF32 split (hi/lo,
C = Ah·Bh + Ah·Bl + Al·Bh): 4.9e-8 / 2.3e-6, both PV operands split
too. Kernel probes: chain, partial ctx tile P=65, two row blocks T=96,
random tree H=4, sc=6, T=32, T=128 — 0 bad cells everywhere.

Two probe-caught crash classes documented in the transcript: the
missing mma n-window loop (half the score tile stale) and the
ctx/tree boundary-tile straddle (P ≡ 1 mod 64 read tree rows from
K_cache — only the boundary-value probe caught it).

**Result: 18.07 -> 2.508 ms (−86.1%, 7.2x), 1.73 TF, 108 GB/s
effective KV traffic.** Not yet at the ~273 GB/s DRAM roof: the
thread-per-row softmax scan is roughly half the loop time (identified
next lever, not taken — reduction-correctness risk vs a 7.2x banked
win). D≠128 / T<32 / T>128 keep the shipped CUDA-core kernels;
sm_90/sm_100 stay CUDA-core (tf32 mma.sync is sm_121-only). harness
10/10 PASS × 3 identical runs; multiarch OK; triton/pytorch PASS
(mojo: pre-existing platform gap).

## Round 21 — linear-attention: tensor NO-GO at the tolerance gate, GEMM restructure SHIPPED (2026-12-09)

Baseline 5.372 ms e2e (round-18 state). The round-21 mandate: tensorize the
phi-KV and KV-phi GEMMs. **Tolerance gate FIRST, and it is a hard veto:**
bar 2e-3 + 2e-3·|ref| vs a CPU double reference, with the num/den ratio
~1 in magnitude — an effectively ABSOLUTE ~2e-3 bar on outputs of magnitude
up to 1e2. Probes (both GEMMs in candidate precision, den/ksum fp64):
plain tf32 100% of cells bad, worst 321-440x over bar; 3xTF32 (the T52
split scheme) 100% bad, worst 321-473x. tf32's 2^-11 operand rounding is
~30x the bar before any accumulation, and the all-positive denominator has
zero cancellation to hide residual error. Control: the fp64 pipeline
measures 0/1408 bad (worst 7.6e-6) — the framework is sound. **No tensor
path can meet this bar.**

Stage timing then redirected the effort: phi 0.031 / KV 0.747 / ksum
0.040 / **output 3.187 ms** — the output kernel was thread-per-element,
recomputing the num dot AND the den dot for every (m,c) element (2·1.28e8
scalar FMAs). Plus ~1.05 ms of per-call malloc/free (the round-8
"NEGLIGIBLE" verdict was scale-dependent, as the round-18 memory warns).

Shipped restructure: (1) num = phiQ·KV via the file's own dead
la_num_kernel (64x64/4x4 regblock, fp32 reg accumulators — the k-dim is
d<=128, the sum is exact to <2^-20 relative, KV rounds to fp32 once by the
same single rounding the old (double)num->float store performed; measured
0 bad cells at every harness shape); (2) den = phiQ·ksum ONCE PER ROW
(32-lane split-dot + shuffle reduce, 0.004 ms); (3) pure divide+scatter
epilogue (0.012 ms); (4) workspace caching (muon-optimizer pattern,
static grown-on-demand buffers).

Probe-caught failure: the first den grid covered only 8 warps/block = 8
rows/block — M=32 (neg-K) left rows 8-31 reading uninitialized slack →
inf. Fix: rows-per-block = warps-per-block explicitly, grid = ceil(M/8).
This is the "M not divisible by the block" class — the harness's small-M
cases exist to catch exactly this.

**Result: 5.372 -> 1.141 ms (−79.2%, 4.7x).** Remaining floor: the
phiKᵀ·V fp64-out regblock (~0.75 ms, traffic-bound at 64x64 tiles) and
the num regblock (~0.19 ms) — next levers are wider tiles / cp.async
staging / fp32-accum+fp64-fixup for KV, not taken this round. harness
9/9 PASS; multiarch OK; triton/pytorch PASS (mojo: pre-existing platform
gap).

## Round 21 — multi-head-latent-attention: 6-call 3xTF32 score+latent GEMMs SHIPPED (2026-12-09)

Baseline 4.807 ms (0.24 TF, six-kernel CUDA-core absorption pipeline,
round-5 ship). The round-21 hint said "latency-bound — adjudicate first";
per-stage timing overturned it: the two dots over the 576-wide cache rows
(ml_maxL 0.629 + ml_weights 2.763 ms) plus the serial softmax-state merge
(0.279 ms) are 3.67 ms of the 4.30 ms kernel time — genuine GEMM work,
not latency.

**Tolerance gate FIRST, and the standard 3xTF32 split FAILS it**: bar
1e-3 + 1e-3·|ref| vs double. Plain tf32: 100% of cells bad, worst 84-110x
over bar. 3xTF32 (T52, drops Al·Bl): 456/512 cells bad, worst 13-20x —
the dropped term sums to ~1e-1 raw over K=576 (it is NOT a fixed 2^-22
floor; it scales with K·|a||b|). The **6-call split** — split each low
part again (al = alh + all_, bl = blh + bll) and keep
Ah·Bh + Ah·Bl + Al·Bh + alh·blh + alh·bll + all_·blh, dropping only the
~2^-33 all_·bll cross — measures raw score err 5-7e-4 and end-to-end
worst err/bar 0.07-0.16 across 10 seeds (6-14x margin), with the softmax
sensitivity (uniform score noise ε → ~355·ε bar ratio) folded in. Same
split on the latent GEMM: per-element err ~5e-7; the FULL chain (6-call
scores + 6-call latent + f32 projection) is 0.07-0.16 worst err/bar,
0 bad cells at every probed shape and seed. Shipped-kernel verification:
harness 11/11 PASS; full-head (not sampled) edge probe at 4 shapes 0 bad;
perf-shape 4-seed sweep worst 0.014.

**Shipped restructure** (stage by stage): score GEMM q̃·c^T batched over
heads as 6-call mma (16 heads × 256 positions per block, register
accumulators, rope as k-columns of the same GEMM) — 3.392 → 0.312 ms;
softmax state via per-tile (max, Σexp) partials + parallel two-stage
reduce (exact online-softmax merge algebra) — 0.279 → 0.003 ms; weights
elementwise from the stored scores — the 2.763 ms recomputed dot
disappears into 0.006 ms; latent GEMM w·c as the same 6-call mma —
0.352 → 0.229 ms; workspace caching kills ~0.5 ms of per-call mallocs.
qtilde and proj are batched GEMVs with per-head B matrices — mma
B operands are shared across the M rows, so these are structurally
inexpressible: CUDA-core kernels stand (0.277 ms, 30% of the new wall).

**Probe-caught crash class**: a once-only cudaFuncSetAttribute (max dynamic
smem set with the FIRST call's size) left every later larger shape
silently unlaunched — each shape alone in a fresh process PASSED, and only
a deliberately multi-shape probe exposed it. Fix: set the attribute every
call, delegate to the CUDA-core path if refused. Single-shape test suites
cannot see cross-call state bugs.

**Result: 4.807 → 0.909 ms (−81.1%, 5.3x), 1.27 TF.** Remaining floor:
the score GEMM 0.312 ms and latent 0.229 ms are staging-bound (cp.async
pipelining identified, not taken); qtilde+proj 0.277 ms mma-inexpressible.
harness cuda PASS (11/11, 3 identical runs); multiarch OK (sm_90/sm_100
keep the CUDA-core pipeline); triton/pytorch PASS (mojo: pre-existing
platform gap).

## Round 21 — causal-attention: 3xTF32 mma tensor flash SHIPPED (2026-12-09)

Baseline 2.186 ms (0.78 effective TF) at the perf shape M=5000, d=128 —
the round-21 queue's only "already tensorized" row, flagged squeeze-only.
The audit disagreed: only the QK GEMM was on tensor cores (tf32 WMMA);
the PV GEMM — the larger of the two, K-dim = M — still ran on the fp32
regblock, and the whole pipeline paid a 100 MB score-matrix round trip
(write + lse read + PV read ≈ 0.21 GB DRAM).

**Adjudication.** The standing "flash loses at single-head" conclusion
(transcript: materialized 8.0 ms vs warp-per-row flash 32.7 ms) was
measured against a WARP-PER-ROW flash — the no-amortization extreme. A
64-row-block mma flash amortizes every staged K/V tile across 64 rows and
puts BOTH GEMMs on tensor cores. Re-opened.

**Tolerance gate FIRST:** harness bar 2e-3 + 2e-3·|ref| vs a CPU double
reference (the loosest bar in the attention family). 3xTF32 split
(hi/lo, C = Ah·Bh + Ah·Bl + Al·Bh) on both GEMMs: full-kernel probes
vs the double reference — 0 bad cells at M=1/63/64/65/129/256/512/
1023/1024, worst abs err 2.0e-7, worst err/bar 1e-4 (three orders
under). The 6-call lo sub-split that the 1e-5 bars needed is not
required at 2e-3.

**Result: 2.186 -> 1.836 ms (−16.1%), 0.78 -> 3.49 effective TF.**
Ladder: 64-row flash 1.982, + MHA-style 8-lane softmax row-split
(uniform xor-tree shuffles, exp/store row-gated only) 1.836. Stage
split: QK-only 0.840 / PV-only 1.123 — phases serialize; K/V staging +
softmax passes are the remaining floor. Both next levers are smem-infeasible:
128-row blocks need 129.5 KB > the GB10's ~99 KB block cap, and a second
32 KB KV buffer for cp.async double-buffering breaks the same cap. The
cap exceeded probe is itself documented: cudaFuncSetAttribute fails
SILENTLY (invalid argument swallowed) and the bench reports 0.001 ms —
a 3000x phantom speedup; check the attribute return code.

Gate d==128; every other shape delegates to the materialized pipeline
(renamed ca_cuda_core_solve, factored per the family dispatch pattern);
sm_90/sm_100 route everything there (mma.sync tf32 PTX is
ptpxas-rejected on sm_90). Harness 10/10 PASS (both examples, M=1..5,
d=128 partials, M=256 d=64, perf shape with 12 sampled rows across the
causal triangle); multiarch sm_90a/sm_100a/sm_121 OK; triton/pytorch
PASS (mojo: pre-existing platform gap — /tmp/p2env/bin/mojo absent,
fails on the unmodified baseline too).

Teaching: when a design conclusion is quoted across rounds, re-check
WHICH variant of the losing design it was measured against — the
warp-per-row flash's 1:1 row-to-prefix relationship is not a property
of flash, it is a property of that block size.

## Round 21 — lora-linear: 3xTF32 mma tensor base GEMM SHIPPED (2026-12-09)

Baseline 1.932 ms recorded (re-measured 1.952 ms median of 6, 4.59 TF)
at the perf shape batch=256, d_in=d_out=4096, rank=64. The round-21 hint:
"base + 2 LoRA GEMMs fp32; tf32/3xTF32 per tol". The base GEMM (x·Wᵀ,
8.6 of 8.9 GFLOP) is the dense-GEMM shape the muon/matrix-multiplication
machinery covers; the two LoRA passes are rank-64-shaped (0.03 GFLOP) —
mma-inexpressible, they keep the exact CUDA-core regblock.

**Tolerance gate FIRST** (/tmp/lora21/probe_tol.cpp, harness
distributions, double reference, spec bar 1e-3 + 1e-3·|ref|): plain
tf32 3-8/600 cells BAD (worst err/bar 1.29-1.85) — at |ref|~25 the bar
is ~2.5e-2 while tf32 product noise sums to ~4e-2. 3xTF32 with per-
k-block correction merge: **0 bad cells every seed, worst err/bar
0.0012-0.0018** — the fp32-seq control measures 0.0038-0.0055 (the bar
tolerates fp32-accumulation reassociation, not exactness). The dropped
Al·Bl term is a fixed 2^-22-relative floor, cannot sum constructively.

**Shipped**: 128×128-tile 3xTF32 mma.sync m16n8k8 base GEMM (2-stage
cp.async, XOR-swizzled A, +8-padded B, Hilbert raster, zero-padded
exact edges). Wᵀ needs no transpose copy: the B side stages one float4
of 4 consecutive k per W row and transposes into the k-major smem tile
(4 scalar smem stores) — the same form as the shipped regblock's B side.
The LoRA pair always runs the CUDA-core path (kernel 2 is N=rank-shaped,
kernel 3 needs the alpha/beta accumulate epilogue; the tensor base fully
writes output first, which keeps kernel 3's RMW safe). Gate batch ≥ 128
&& d_out ≥ 128 && d_in ≥ 32; the whole edge suite keeps the exact fp32
path (renamed lora_cuda_core_solve, sm_121 dispatches — including the
LoRA-only tail after the tensor base ran). sm_90/sm_100 keep the
CUDA-core path entirely.

**Result: 1.952 → 1.712 ms (−12.3% vs median; −10.5% vs the fastest
baseline run).** The tensor base alone is ~1.445 ms ≈ 5.9 TF vs the
regblock base's ~1.68 ms ≈ 5.1 TF — the M=256-row class ceiling (2
row-tiles of 128; the M=1024 multi-lora shape reached 11.6 TF on the
same machinery). The LoRA pair alone measures **0.267 ms** (W=nullptr
internal entry) — a rank-64 GEMV-shaped floor, the same class as
multi-lora's 0.25 ms pair, and now ~16% of the wall. That pair is the
adjudicated remaining floor: rank < the mma k-dim, and its N/K dims are
the rank itself.

harness 5/5 PASS ×5 runs; multiarch OK (sm_90a/sm_100a/sm_121);
triton/pytorch PASS (mojo: pre-existing platform gap — no
/tmp/p2env/bin/mojo binary, fails on the unmodified baseline too).

## Round 22 — paged-chunked-prefill-attention: fp16x2 tensor prefill SHIPPED (2026-12-10)

The round-18 NO-GO (1.76x tolerance, adjudicated on precision) reopened
with the mandated probes. Measured first: fp16 vs tf32 mma rate at the
16x16-score-tile shape — fp16x2 Ozaki-2 (m16n8k16, 3 passes) 4.92 TF
useful vs 3xTF32 (m16n8k8, 3 passes) 0.95 TF; the shipped fp32 FMA dot
runs at 18.3 TF useful, so the mma LOSES to the CUDA-core dot head-to-
head and the win cannot be the mma rate. The actual mechanism: the
shipped kernel re-stages every query token's full causal prefix per
(token, kv-head) = 17.2 GB of KV traffic at the perf shape; a 16-row
mma tile processes 16 query rows per staged page (~1.1 GB) and the mma
is what makes the 16-row score compute fit one block.

Precision gate on the spec's own distribution (q_scale=20, fp64 ref):
end-to-end worst err/tol 0.009 (fp16x2) / 0.013 (3xTF32) at L=4096 —
both 75-110x under the 1e-3+1e-3 bar. fp16x2 shipped (more accurate
AND 5.2x the tf32 mma rate).

The round-18 residual 1.76x was two cross-lane softmax bugs, found with
an end-to-end probe rather than the (exact, and therefore misleading)
isolated score-tile probe: per-row weight-sum L_run is quad-partial and
needs a quad xor1/xor2 SUM reduction at normalization time, and PV needs
the full 16-key weight row staged to per-warp smem (P) with fp32 FMA
over the staged V page. Integration traps caught by the harness: smem
opt-in over-request silently no-ops the launch (99KB device cap — check
the attribute return or request the exact size), per-warp P in static
shared memory drops occupancy to zero (must be dynamic), and the Q
staging loop only covered the warp's 32-thread residue class (1/G of
each head slice at G=4 — invisible to the single-warp probe).

Bench: 169.862 -> 30.592 ms best-of-5 (-82.0%, 0.39 -> 2.15 TFLOPS).
Decode rows keep the shipped GEMV path (0.63 GB staging-bound) via a
compacted row list; non-qualifying shapes fall back to the shipped
kernels. Harness 10/10 PASS incl. perf-shape; multiarch OK (sm90/100
unchanged shipped path); triton/pytorch PASS (mojo: pre-existing
platform gap). Remaining floor: decode-row staging (~2.5 ms at the DRAM
wall) plus the tensor prefill itself (~28 ms measured vs ~7 ms staging
floor — the softmax scan and PV FMA dominate; a tcgen05 or larger-tile
form is the only untried lever).

## Round 22 — differential-attention: fp16x2 tensor path SHIPPED (2026-12-11)

The round-18 NO-GO (cross-lane softmax barrier "doubled" for two maps)
reopened on the paged-chunked-prefill breakthrough the same round: the
1.76x residual was two integration bugs (quad-summed L, P-to-smem PV),
not a precision wall, and the payoff bound had priced only the 3xTF32
variant. Re-measured at the 16x16-score-tile shape: fp16x2 Ozaki-2
(m16n8k16, 3 passes) 4.92 TF useful vs 3xTF32 0.95 TF — and the win
is neither: the fp32 FMA dot runs 18.3 TF useful, so the mechanism is
the 16-row block amortization of KV staging (the shipped warp-per-row
flash re-reads the causal prefix per row; the tensor block processes 16
rows per staged tile), exactly the paged-prefill mechanism.

Precision gate: end-to-end fp64 probe at the spec's ±30 score range,
worst err/tol 0.009-0.013 — 75-110x under the 1e-3+1e-3 bar. The
"doubled barrier" never materialized: two maps = two independent
quad-partial L sums, each needing the same quad-xor reduction the
single-map kernel needed — additive, not a new mechanism.

Design: 16-row x head blocks, 8 warps, 16-key tiles; QK on warps 0-1
(warp = map) with per-(row,map) online-softmax state, quad max exchange,
quad-summed L in smem; PV on all 8 warps as fp32 FMA over the staged V
tile with per-map accumulators kept separate (exact epilogue
acc1/L1 − λ·acc2/L2); block-wide RMS reduce; D2==128 gate, everything
else on the shipped two-phase flash. Integration traps (probe-caught,
documented in the transcript): divergent full-mask shfl_xor under a
per-lane continue deadlocks sm_121 warps (no-continue fix, dead lanes
contribute 0); r_old must be staged EVERY tile (stale values
double-rescale); the per-tile weight sum is local (the stored sL merge
owns the running total); m_run updates in exactly one place.

Bench: 147.694 -> 29.789 ms best-of-5 under flock (-79.8%,
0.47 -> 2.31 TFLOPS). Harness 13/13 PASS incl. perf-shape sampled
rows; multiarch sm90/sm100/sm121 OK (non-128 shapes keep the shipped
fallback); triton/pytorch PASS (mojo: pre-existing platform gap —
binary absent, fails on the unmodified baseline too). Remaining floor:
PV fp32 FMA + the softmax scan dominate the ~30 ms; the staging floor
is ~2 GB of KV traffic — a tcgen05 or larger-tile PV form is the
untried lever (mma cannot help PV: the weights are per-row scalars, not
a matrix).
