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
