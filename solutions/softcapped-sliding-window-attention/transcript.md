# softcapped-sliding-window-attention — transcript

## Goal

LeetGPU #152 (hard). Gemma-2 local attention: causal sliding window
(j ∈ [max(0, i−w+1), i], window counts itself) with logit soft-capping
s = cap·tanh(QKᵀ/(√d·cap)) — scale BEFORE the cap — and GQA
(g = h/(Hq/Hkv), consecutive query heads share a KV head). Perf shape
Hq=16, Hkv=4 (group 4), S=4096, d=64, w=1024, cap=10.

## Design

Flash family with overlapping-window block sharing:

- **`sw_kernel<D>` (solo)** — block per (8 query rows, head), 8 warps:
  the block's 8 rows have windows spanning [row0−w+1, row7] — the tile
  walk covers that union; each tile (128 KV rows) is staged once
  cooperatively, and each warp consumes only its own window ∩ tile
  (`lo = max(t0, i−w+1)`, `hi = min(t0+tn−1, i)`). Tile max per warp,
  per-row scores cached in per-warp smem slots, exp-accumulate with
  lane-partitioned features.
- **`sw_kernelG<D, G>` (GQA-shared, G ∈ {2, 4})** — block covers G
  query heads × 8 rows (G·8 warps, one KV head): the staged tile serves
  all G heads — G× less K/V traffic. Score slots per warp
  `s_sc[warp·TILE + r]`.

The tanh cap is applied per score in both passes; tanh's monotonicity
means the tile max could be taken on raw scores (cap once), recorded
as a deferred micro-opt.

## Development with failures

1. **Only the `<128>` template instantiation was opted in for >48 KB
   dynamic smem** — the mq case (d=64: smem = 2·128·64·4 + 8·128·4 =
   69.6 KB) launched with `cudaErrorInvalidValue`, wrote nothing, and
   the spec read 777 sentinels for every row of the d=64 heads. The
   perf-shape case (also d=64) would have failed the same way.
   **cudaFuncSetAttribute is per-instantiation — every template bucket
   whose smem can exceed 48 KB needs its own opt-in, and a failed
   kernel launch is silent unless you check the error.**
2. First GQA-shared cut compiled clean but wasn't measured until the
   spec passed — 35.3 → 16.98 ms (2.1×). No correctness issues: the
   per-warp score slots and block-uniform tile walk carried over.

## Verification

- `harness/specs/softcapped-sliding-window-attention.cu`: statement
  example (hand-checked 12 values, cap=1 — the cap-vs-scale order
  trap), single token (output = V row), w=1 (inclusive-window trap:
  output = V exactly), w=3/w=4 (off-by-one), w ≥ S (plain causal),
  small cap 2 with ±30 pre-cap scores (saturation), GQA mapping
  (8/2 heads), multi-head non-pow2 (S=255, w=37), multi-query (S=333,
  w=100), perf shape — full (head, row) sweeps for small cases,
  sampled heads with all rows for big ones, against a CPU double
  reference. Tolerance 1e-5 + 1e-5 rel (platform's). All 11 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at Hq=16, Hkv=4, S=4096, d=64, w=1024, cap=10, best of 5:

| variant | time | throughput |
|---|---|---|
| solo (per-head staging) | 35.33 ms | 0.24 TFLOPS |
| GQA-shared ×4 (shipped) | **16.98 ms** | 0.51 TFLOPS |

The K/V read floor: 8192/4 blocks (after sharing) × 1031 union rows ×
64 dims × 2 tensors × 4 B ≈ 1.1 GB → ~4.7 ms at DRAM peak; the rest is
the two-pass exp/tanh work over 16·4096·1024 windowed scores. The
block-stride overlap waste (8 rows per 1031-row union) is <1%.

## Teaching pass

- **Overlapping windows share staging within a block**: 8 consecutive
  rows' windows overlap in 1024 of ~1031 keys — staging the union and
  slicing per warp costs nothing and saves 8× re-reads; adding the GQA
  group dimension multiplies the saving again.
- **Template buckets multiply cudaFuncSetAttribute obligations.** The
  smem size depends on the template parameter; an opt-in for one
  instantiation does nothing for the others. Any d > 47 in this kernel
  needs the attribute — the spec's d=64 cases caught it.
- **A failed launch writes nothing**: the 777-sentinel prefill turned
  "kernel didn't run" into visible garbage instead of stale zeros —
  the sentinel discipline paying off again.
- **tanh soft-capping is monotonic** — max(capped) = cap·tanh(max(raw)/
  cap) — so the max pass can skip the tanh. Not needed here (35→17ms
  came from traffic), but it's the free pass-1 halving if compute-bound.
