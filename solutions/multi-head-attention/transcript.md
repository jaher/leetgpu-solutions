# Multi-head self-attention — transcript

## Goal
Per head i (d_k = d_model/h): `softmax(Q_i K_iᵀ/√d_k)·V_i` where Q_i/K_i/V_i are
column slices [i·d_k, (i+1)·d_k) of the N×d_model inputs; outputs concatenate back
into the same columns. Full (non-causal) attention. Perf shape N=1024, d_model=1024.

## Design (shipped)
The flash-attention kernel (warp-per-row, lane-per-key online softmax, float4 I/O,
butterfly merge carrying (m, L, acc)) from the softmax-attention solution, run once
per head with a **column offset**: the kernel's `d` becomes d_k and all Q/K/V/output
accesses add `head_off` with row stride d_model. The strided column slice keeps
float4 coalescing within each row (offset is dk-aligned when dk%4==0).

Three dispatch paths by d_k:
- `dk % 4 == 0 && dk ≤ 128` — float4 flash path (the perf shape's dk=64 lands here).
- `dk ≤ 128` — scalar flash twin.
- `dk > 128` — two-pass fallback (the register accumulator can't hold more than 128
  columns): pass 1 computes per-row (m, L) with no accumulator; pass 2 recomputes
  scores per 128-column chunk and accumulates `exp(s−m)·V` directly, then normalizes.

## Development (failures and fixes)
- The first cut had no dk > 128 path (register `acc[128]` silently truncates) — caught
  by inspection while writing the spec; added the two-pass fallback and a dk=512 spec
  case before first run. All cases passed on the first run.
- NaN guards (`m == -INFINITY` rescale guards) carried over from the softmax-attention
  work — rows of all -inf scores can't occur with finite inputs but the guards stay.

## Verification
- `./harness/test.sh multi-head-attention` → **PASS**: statement example 1
  (hand-checked), N=1 single head, dk=2 scalar path, dk=64/h=16, dk=32/h=8, dk=512
  wide-head fallback, perf shape N=1024 dm=1024 h=16 — double-precision reference
  (O(N²·d_model) — ~30 s one-off), tolerance 1e-3.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral flash attention).

## Benchmarks (GB10, 2026-11-29, N=1024 dm=1024 h=16, best of 5)
- **10.42 ms** — 4.29 GFLOP of attention at 0.41 TFLOPS. The flash kernel is
  bandwidth-shaped here: Q/K/V re-streamed per head (16 heads × 12 MB of strided
  column slices = 192 MB effective) plus the N² score pass per head. The
  softmax-attention kernel measured 1.94x over naive on its shape; the head-split
  multiplies the streaming by h (no shared reuse across heads of the same rows).
- **Checklist**: online softmax ✓; warp shuffles ✓ (5-tuple butterfly); float4 I/O ✓
  (dk%4 gate with scalar twin); smem KV staging ✓; tensor cores — evaluated: mma.sync
  for the score pass is the next step (as in gemm's sm90 variant), deferred; head
  fusion (one kernel over all heads, reusing K/V row loads across heads via larger
  tiles) — the natural optimization, deferred: correct-first shipped.

## Teaching pass
- Multi-head attention over column-sliced inputs is the SAME flash kernel run h times
  with an offset — provided the kernel treats `d` as the head width and strides rows
  by d_model. One kernel, three dispatch paths by width, zero new math.
- The register accumulator bounds the head width: acc[d_k/4] float4s per lane caps
  d_k at 128. Beyond that, two passes (statistics, then chunked accumulation with
  score recomputation) restore correctness at ~2x the score FLOPs — a clean trade
  the perf shape never hits (d_k=64).
- Column-sliced attention reads are strided by d_model: coalescing survives because
  the slice is contiguous WITHIN a row — the head offset must stay 16B-aligned
  (d_k % 4 == 0) or the float4 path needs a scalar twin.

## Deep optimization round (audit 2026-11-30)

Perf shape N=1024, d_model=1024, h=16 (dk=1024, wide-head two-pass path),
4.29 GFLOP. Baseline **10.28 ms (0.42 TFLOPS)**.

Variants measured (all correctness-gated):
- float4 dot in the ml/chunk kernels: 10.33 ms — no win; the wide-head
  path is compute-issue-bound (fp32 FMA chain over dk=1024), not
  load-bound. Reverted.
- e-cache (materialize exp(score−m) into an (N, N) buffer once per head,
  chunk kernels read it): 33.9 ms — the e-cache kernel serializes the
  N² dk-dots into 1M single-thread 1024-dots; rejected.
- lane-split-dot (32 lanes split each key's dot + shuffle reduce): 52.5 ms
  — 32x fewer keys in flight per warp; work-starved. Rejected.

Verdict: the lane-per-key two-pass structure stands at 10.3 ms for this
extreme dk (the dot is 32 lanes × 1 key, which maximizes key-level
parallelism); the win would need tensor-core attention (fp16) which the
fp32 spec tolerance chain doesn't admit at dk=1024 with 1e-4 tolerances.

Phase-2 note: triton/pytorch already converted to fp32 in the sweep
commit (0.13/0.51 ms at their smaller spec shapes).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: head bases are head*dk into rows of d_model, so
dk % 4 != 0 misaligns every head's q/K/V loads and O stores (float4 would
fault). The scalar flash kernel covers dk % 4 != 0; the perf shape
dk=64 (d_model=1024, h=16) always takes the float4 path. Harness PASS.

## Round-21 tensor path (3xTF32 mma flash, 2026-12-09)

The round-18/21 technique family applied to the perf shape's actual head
width: dk=64 (N=1024, d_model=1024, h=16). The shipped kernel ran the
per-head flash warp-per-row at 0.42 TF; the two GEMMs of the flash loop
(QK^T and W·V) are tensor-core work, and the per-head host loop restreamed
K/V per row-block with no cross-head reuse.

**Tolerance gate FIRST** (bar 1e-3 + 1e-3·|ref| vs double reference).
Host probe `/tmp/mha21/probe_tol_dk64.cpp` at the harness input
distribution (uniform [-1,1], dk=64, N=1024 keys): plain tf32 QK leaves
worst raw score error 3.1e-2; the end-to-end softmax+PV simulation puts
worst |dout|/bar at 0.33x — margin exists but is seed-dependent and thin
(one adverse seed over). 3xTF32 split-precision (hi = tf32(x),
lo = x − hi; C = Ah·Bh + Ah·Bl + Al·Bh) measures 7.3e-6 raw and 0.000x
end-to-end — orders under the bar. Plain tf32 rejected; 3xTF32 shipped,
same split on (weights, V) for PV.

**Fused restructure**: ONE launch, grid (ceil(N/128), h) — the per-head
host loop disappears; 128 query rows per block, 16 warps, KTILE=64 keys
per inner tile. Warp decode: trow = warp>>2 owns rows [trow*32, +32) (two
16-row m-fragments); role = warp&3 owns keys [role*16, +16) in QK and
dims [role*16, +16) in PV (two 8-dim n-windows each). The 4x4 warp grid
tiles the 128x64 score tile exactly once — no duplicated work, PV
accumulators whole in one warp's registers (the multi-head-cross-attention
KTILE=64 lesson).

Measured ladder on this hardware (/tmp/mha21/dbg*.cu, best-of-5, all
correctness-gated against the exact double reference):
- 32 rows / KTILE 32 (mhca D=128 geometry, PV remapped): 2.542 ms
- KTILE 64 (2 n-fragments per QK warp): 2.013 ms
- 64 rows (sta geometry): 1.104 ms
- + 8-lane softmax row-split (xor tree combine): 0.984 ms
- + 128 rows (2 m-fragments per warp, K/V staged once for 128 rows):
  **0.761 ms (5.65 TFLOPS)** — 13.5x over the 10.277 ms baseline.
- Phase split at the final geometry: QK-only 0.790 / PV-only 0.821 —
  phases overlap substantially; the remaining ~0.2 ms is staging/softmax.

**Probe-caught crash classes** (both reproduced and fixed before ship):
1. PV dim decode: porting the mhca D=128 decode (drole*16 + df*4 + g)
   covers only dims 0..19 of each 32-block — 4092/65536 cells bad with a
   clean per-colblock signature. Fixed: df spans 2 chunks of 8
   (drole*16 + df*8 + g) — exact single coverage of all 64 dims.
2. Softmax shuffle deadlock at small N: gating the whole 4-lane group body
   on gi < N makes the full-mask __shfl_xor_sync warp-divergent — the
   kernel hangs at N=1 (harness has an N=1 case). Fixed: the xor tree is
   UNIFORM across the warp; only loads/stores are gated. Out-of-range rows
   compute garbage that is never stored.

Full-kernel edge probes vs the exact double reference: 0 bad cells at
N=1/33/64/65/96/127/128/129/255/256, the perf shape (worst |err|/bar
1.5e-4), and dk=64 generality shapes (N=32 dm=128 h=2, N=96 dm=640 h=10).

**Gate**: dk == 64 only; every other shape (odd dk, dk<64, dk>128
wide-head two-pass) delegates to the CUDA-core kernels
(mha_cuda_core_solve, renamed from solve by this round). sm_90/sm_100 keep
the CUDA-core kernels entirely.

Verification: harness 7/7 PASS (statement example, N=1, dk=2 scalar,
dk=64, dk=32, dk=512 wide, perf shape); multiarch OK; triton/pytorch PASS
(mojo: pre-existing platform gap — /tmp/p2env/bin/mojo absent, same
failure on the already-shipped speculative-tree-attention).

Bench (GB10, flock, best of 5, 3 repeats): **10.277 -> 0.761 ms
(-92.6%, 0.42 -> 5.65 TFLOPS)**.
