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

## Round-21 tensor path (3xTF32 mma flash)

**Design.** The two GEMMs of the flash loop (QK^T and W·V) were running
on CUDA cores at 0.51 TF — the 16.9 ms wall was dot-product compute,
not traffic (the KV floor is ~0.5 ms). The sm_121 file now carries a
3xTF32 `mma.sync.m16n8k8` tensor flash mirroring the
speculative-tree-attention geometry (fragment layouts re-validated on
this hardware by standalone numeric probes: QK layout
`/tmp/sw21/geom_probe.cu`, PV layout `/tmp/sw21/geom_pv7.cu`):

- Block = 64 query rows × one query head, 16 warps, grid
  (ceil(S/64), Hq); smem 49,920 B (sQ 64×64, sKV 64×64 shared K/V^T,
  sSc 64×64 scores→weights in place, 3×64 softmax state).
- Key tiles of 64 walk the block's union window
  [row0−w+1, row0+63] (17 tiles at the perf shape). Per tile:
  QK warp (wt=w>>2, kr=w&3) — 16 rows × 16 keys, 2 n-frag × 8
  k-steps × 3 splits = 48 mma; softmax thread-per-row caps every score
  (s = cap·tanh(raw/cap), raw already scaled — monotone, so the max
  runs on capped values), updates m/L online, overwrites sSc with exp
  weights; PV warp (wt, dr=w&3) accumulates 16 rows × 16 dims over
  all 64 keys — 48 mma, accumulators never split across warps.
- Window/causal mask in the QK epilogue on GLOBAL indices:
  allowed ⟺ max(0, row−w+1) ≤ key ≤ row; masked cells get −inf → exp
  gives exactly 0. Rows ≥ S stage as zeros and never store.

**Tolerance gate (first).** Harness bar 1e-5 + 1e-5|ref| vs double
reference. Host probe (`/tmp/sw21/probe_tol.cpp`, exact double softmax
around candidate dot precisions): plain tf32 QK leaves worst
final-output error 2.0e-4 (perf shape) / 2.0e-4 (small-cap
saturation) — 20× over the bar. 3xTF32 split-precision measures
2.9e-8 / 5.0e-8 — 200× under it. Same 3x split on (weights, V) for
PV.

**Gate.** d == 64 only (the perf shape's head width); every other
width, and every shape on sm_90/sm_100, keeps the shipped CUDA-core
kernels (common file refactored to `sw_cuda_core_solve`, per-arch
files dispatch — the established family split).

**Probes.** Boundary values, all 0 bad cells vs a CPU double
reference: w=65/64/63 (tile-straddling window), S=65/129
(row-block straddle), w=1 (single-key), w=8192>S (full causal),
group=1 (no GQA sharing), and a FULL 16-head sweep of the perf shape
(the harness samples only 3 heads there). Harness 11/11 PASS ×3
consecutive runs; multiarch sm_90a/sm_100a/sm_121 all OK;
triton/pytorch PASS (mojo: pre-existing platform gap).

**Bench (GB10, sm_121, best of 5, under flock).**

| variant | time | throughput |
|---|---|---|
| CUDA-core GQA-shared (round 10) | 16.717 ms | 0.51 TFLOPS |
| 3xTF32 tensor flash | **6.781 ms** | 1.27 TFLOPS |

−59.5%. Remaining wall: the per-head grid re-reads each KV head's
windows 4× (logical 570 MB vs 142 MB distinct — L2-dependent), and
the thread-per-row softmax scan is serial within each tile. A
grouped-KV redesign (2 heads/block, sSc halved via register-resident
weights) is the identified next lever, not taken.

**Teaching.** A softcap does not make a flash kernel memory-bound —
the cap only bounds the exp() argument; the dots are still GEMMs and
still belong on tensor cores. And: the monotone-cap trick inverts
under tensorization — capping every cell is already paid for in the
softmax pass, so the max runs on capped values for free.
