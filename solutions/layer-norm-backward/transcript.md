# LayerNorm backward — transcript

## Goal
dx, dgamma, dbeta for LayerNorm over (N, C) fp32, given the forward pass's mean/rstd
(no recompute, unlike #142). Perf shape N=16384, C=4096. All three outputs arrive
un-initialized — every element must be written.

## Design (shipped)
Same fused shape as rms-norm-backward: one block per 128 rows; per row, two global
reduction passes (m1 = mean(g), m2 = mean(g·x̂), g = dy·γ, all double with hi/lo
shuffles), then dx written and dy·x̂ / dy accumulated into per-block DOUBLE smem
partials (2·C doubles = 64 KB at C=4096); a column-reduce kernel folds the
[num_blocks][C] double partials into dgamma/dbeta (one clean write per element).
Three dispatch paths: fused (C ≤ 6144), huge-C atomics fallback (C·8 > 96 KB — no
smem partials, global atomicAdd onto zeroed dgamma/dbeta), plus the statement's
precision floor handled by doubles everywhere in the reduction chain.

## Development (failures and fixes)
- **One column off by 0.14, then 0.0078 — the fp32 partial chain.** First version:
  fp32 smem partials + fp32 reduce. Single worst column error 0.14 (sequential fp32
  sum bound: 1024 partials × 6e-8 × ~2000). Fixing only the reduce to double left
  0.0078 — the PARTIAL VALUES themselves were rounded to float at write-out
  (1024 × ulp(±3600) ≈ 2.4e-4 random → √1024 × 2.4e-4 ≈ 7.7e-3, exactly the residual).
  Doubles end-to-end (smem partials → global partials → reduce) cleaned it up.
- **Register-partials detour (rejected).** Moving the partials to per-thread register
  arrays (32 doubles/thread, no smem) spilled or throttled occupancy: 18.8 ms — 2.5x
  WORSE than double-smem. Doubles in smem (64 KB/block) cost some occupancy but stay
  far ahead.
- **LB sweep**: rows-per-block 16 → 32 → 64 → 128 → 256 measured 9.77 / 7.93 / 7.51 /
  7.13 / 9.00 ms. LB=128 ships (fewer partial buffers and block-count overhead without
  starving the SM of blocks).
- Spec compile fix (address-of loop variable in a filler expression) — mechanical.
- The huge-C fallback initially broke C=16384 twice: once launching a C·8 = 128 KB
  smem kernel (over the 96 KB opt-in cap found in #142), then a mid-path that still
  needed C·8. Final dispatch: fused (2·C·8 ≤ 96 KB) → huge-C atomics (correctness
  path, grid-stride over rows).

## Verification
- `./harness/test.sh layer-norm-backward` → **PASS**: statement example (hand-checked),
  1×1, 7×61, C=16384 (huge-C path), perf shape. Outputs pre-filled with 777 to enforce
  full coverage; double-precision reference; tolerance 1e-4 (dx) / 1e-3 (dgamma/dbeta).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral reductions + streaming).

## Benchmarks (GB10, 2026-11-29, N=16384 C=4096, best of 5)
- LB=16 double-smem: **9.77 ms** (84 GB/s)
- LB=128 (shipped): **7.13–7.20 ms** — 1.36x over LB=16, ~113 GB/s on ~816 MB
  (x+dy read 3x/row by the fused kernel's reduction+dx passes — the price of not
  staging rows; a 3-pass traffic floor of ~1.2 GB would need smem row staging that
  C=4096 rows × 2 tensors can't fit).
- Register partials: **18.8 ms** — rejected (2.5x worse).
- **Checklist**: coalescing ✓; double precision through the full reduction chain ✓
  (the perf-shape cancellation demands it); smem ✓ (double partials); warp shuffles ✓
  (hi/lo double butterflies); vectorized I/O — evaluated: strided row reads across
  passes are the traffic multiplier, not the load width; tensor cores — NA.

## Teaching pass
- Parameter-gradient reductions are where fp32 dies quietly: each block's partial is a
  big cancelling sum, and THEN you sum 1024 of them. Every intermediate rounded to
  float contributes ulp(magnitude) × √blocks of error — 0.14 absolute on this shape,
  7% of the harness tolerance budget spent on nothing. Doubles must run END-TO-END:
  accumulator, smem, global partials, final reduce. Fixing one link just moves the
  rounding downstream.
- Rows-per-block is a real tuning axis for fused row kernels: it trades partial-buffer
  size and reduce-kernel work against SM occupancy. LB sweep found 1.36x without
  touching the math.
- Register arrays sized by a template constant look free but 32 doubles/thread is a
  spill bomb on GB10 — measure before believing the "no smem needed" argument.

## Efficiency sweep round 8 (2026-12-05)

Baseline re-measure: **7.142 ms** (bench.cu at N=16384, C=4096; 114 GB/s
for the ~816 MB traffic). Pathology: two per-call `cudaMalloc`/`cudaFree`
pairs of 16 MB partial buffers (large-buffer alloc/free synchronizes).
Fixed with cached static buffers grown on demand. Re-bench: **6.586 ms
(-8%, 124 GB/s)**. One dangling free from the splice caught by a
segfaulting harness run and removed before commit. CUDA harness bar PASS.
