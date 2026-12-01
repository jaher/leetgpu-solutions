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
