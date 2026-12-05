# RMSNorm backward — transcript

## Goal
dx and dweight for LLaMA-style RMSNorm over (N, C) fp32 with the per-row statistic
recomputed from x (N=16384, C=4096 perf shape). dx/dweight arrive UN-initialized —
every element must be written.

## Design (shipped)
Fused single pass + small reduction:

- **fused kernel** — one block per 16 rows. Per row: two global reduction passes
  (r = 1/√(mean x² + ε), then c = r·mean(dy·w·x) — the row stays L2-resident between
  passes), then dx written and `dy·xhat` accumulated into a per-block smem dweight
  partial (C floats; 16 KB at C=4096). All statistics accumulate in double with a
  two-int (hi/lo) double shuffle.
- **dweight reduce** — column reduction of the [num_blocks][C] partials into dweight
  (one atomicAdd-free write per element).

x+dy read once, dx written once, partials 16 MB — ~800 MB total, vs 1.5 GB for the
naive 3-kernel cut.

## Development (failures and fixes)
- **dweight accumulated onto garbage.** The first cut `atomicAdd`ed block partials
  straight into dweight, which the spec deliberately does not zero: results were
  `777 + correct`. Fix (first attempt): `cudaMemsetAsync` before the accumulate.
- **GB10 dynamic-smem cap discovered.** At C=16384 the dx kernel wanted 2·C·4 = 128 KB
  of dynamic smem. `cudaFuncSetAttribute(…, 160 KB)` silently returned
  "invalid argument"; the launch then died with a sticky *illegal memory access* that
  killed every subsequent kernel in the case (dx stayed 777, dweight garbage).
  `cudaDeviceGetAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin)` reports 101,376 B,
  but the attribute is only *accepted* up to 96 KB in practice — 99 KB also fails.
  Final rules: query/cap at 96 KB, and a no-staging fallback path for C where
  2·C·4 > 96 KB.
- **Double shuffles degrade to float.** `__shfl_xor_sync(mask, (double)v, off)` has no
  double overload — the value silently converts to float at each exchange. Replaced
  with the hi/lo-int two-shuffle (`shfl_xor_d`).
- **Performance: 3 kernels re-read x+dy three times** (9.0 ms, 75 GB/s) → fused
  single pass (4.71 ms, ~142 GB/s effective on ~800 MB).

## Verification
- `./harness/test.sh rms-norm-backward` → **PASS**: statement example (hand-checked),
  1×1, 2×3, 7×61, C=16384 (smem-limit case, no-staging fallback), perf shape.
  dx/dweight pre-filled with 777 to enforce full coverage. Double-precision reference,
  tolerance 1e-4 (dx) / 1e-3 (dweight, N-sums).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral reductions + streaming).

## Benchmarks (GB10, 2026-11-29, N=16384 C=4096, best of 5)
- 3-kernel cut (rstd / dx / dweight, 1.5 GB): **9.01 ms** (75 GB/s)
- fused single pass + partial reduce (shipped): **4.71 ms** — **1.91x**, ~142 GB/s
  effective.
- **Checklist**: coalescing ✓; double-precision statistics ✓ (memory-bound pass, fp64
  compute free); smem ✓ (per-block dweight partial); vectorized I/O — evaluated: the
  row passes re-read global x/dy per reduction (L2-resident second pass), float4
  staging for C ≤ 3072 would shave the L1 latency but the pass is bandwidth-bound at
  142 GB/s with headroom left; tensor cores — NA (elementwise reductions).

## Teaching pass
- RMSNorm backward needs two per-row statistics (r and the g·x̂ dot); recomputing both
  from x in the SAME pass that writes dx turns three full-tensor sweeps into one.
- The platform pre-fills output buffers with garbage — "not zero-initialized; every
  element must be written" means atomic accumulation needs an explicit memset (or a
  two-stage partial reduction, which is what shipped: 4M potential atomics → 16 MB
  partials + one clean column reduce).
- Two hard platform edges found the hard way: (1) dynamic-smem opt-in caps at 96 KB on
  GB10 despite the device attribute reporting 101,376 — and an over-limit
  `cudaFuncSetAttribute` failure is silent, surfacing later as a sticky illegal access;
  (2) `__shfl_*_sync` has no double overload — the implicit float conversion eats
  precision exactly where you put doubles to protect it.

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **4.733 ms** (bench.cu at N=16384, C=4096; 142 GB/s).
Pathology: per-call `cudaMalloc`/`cudaFree` of the 16 MB dw_partial
buffer (large-buffer alloc/free synchronizes). Fixed with the cached-
workspace pattern. Re-bench: **3.923 ms (-17%, 171 GB/s)**. CUDA harness
bar PASS.
