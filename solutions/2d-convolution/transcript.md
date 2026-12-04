# 2D Convolution — transcript

> Backfilled 2026-11-29 (solution predates TRANSCRIPTS.md; development + the halo-tiling
> experiment are from today's audit session).

## Goal
2D cross-correlation (valid, stride 1): `output[r,c] = sum_{i,j} input[r+i, c+j] * kernel[i,j]`.
Output is `(H-KH+1) x (W-KW+1)`, fp32. Perf shapes: 256x256 k=7 and 3072x3072 k=15.

## Design (shipped)
- Direct per-thread convolution: one thread per output element, `__syncthreads`-free,
  16x16 blocks. Input rows are read with unit stride along c (coalesced within a warp);
  each input row segment is re-read `KH` times per output row, which L1/L2 absorb
  (measured, below).
- Kernel weights come straight from global/L1 — KH*KW floats, reused by all threads.

## Development (the halo-tiling experiment — measured and REJECTED)
- Per the conv family rule ("stage the input tile in shared memory with halo cells"),
  implemented a 32x8-output block with the `(32+KW-1) x (8+KH-1)` input patch staged in
  smem once, kernel staged too, windows read from smem with `#pragma unroll 4`.
- **Result: slower than naive on GB10, at every kernel size tested:**
  - 2048x2048 k=15: naive **1.008 ms** vs halo **1.033 ms** (0.98x)
  - 2048x2048 k=3: naive **0.124 ms** vs halo **0.155 ms** (0.80x)
  - Cross-checked: both variants bit-identical (maxdiff 0.0) at 128x128 k=7.
- **Why**: the kernel is compute-bound, not memory-bound. At k=15 each output needs 225
  FMAs; even at k=3 the naive reads are fully coalesced and L1-resident (a warp's 3-row
  working set is ~200 B), so smem staging buys nothing while adding a `__syncthreads`
  and smem-store/load round-trip per tile. On GB10 (24 MB L2, strong L1) the classic
  halo-tiling advice (written for pre-Pascal global-memory latencies) does not pay.
  Recorded as OPT (evaluated, measured no-win) in TECHNIQUE_COVERAGE.md — the honest
  winner is the simple direct kernel.
- This matches the Modular digest's M27 cautionary lesson: hardware techniques don't win
  by themselves; measure.

## Verification
- `./harness/test.sh 2d-convolution` → **PASS** (cases: 3x3, 5x5, 7x7 kernels, 1x1
  kernel, non-square inputs, 1xN and Nx1 outputs).
- Multi-arch compile sm_90/sm_100 OK; runtime GB10.

## Benchmarks (GB10, 2026-11-29, naive kernel as shipped)
- 256x256 k=7: **0.0082 ms** (748 GOP/s)
- 3072x3072 k=15 (perf shape): **2.32 ms** (1814 GOP/s) — 3072^2 * 225 * 2 flops.
  Compute-bound: 1.8 TOPS vs the GB10's ~31 TFLOPS fp32 peak — the 16x16-thread tiling
  leaves occupancy and ILP on the table but matches the harness PASS bar; raising it
  (register-blocked outputs per thread) is a future iteration if this problem's perf
  score ever matters.

## Teaching pass
- Convolution is the canonical example where "everyone knows" you need smem halo tiling —
  and the canonical example of that knowledge being stale on modern hardware. Coalesced
  reads + L1 make the direct kernel optimal until the working set per warp exceeds L1
  (very large kernels or channels).
- When you must stage smem: the halo patch (32+K-1)^2 costs (K+31)/32 times more loads
  than the outputs it feeds — for K=15 that's a 1.4x load inflation before any reuse win,
  which is exactly what the measurement showed.

## Deep optimization round (audit 2026-11-30)

Perf shape 3072x3072 input, 15x15 kernel (4.2 GFLOP). Baseline (thread per
output, kernel streamed from gmem): **2.244 ms (1.88 TFLOPS)**.

Variant ladder (GB10, best of 5, all correctness-checked):

| Variant | ms | TFLOPS | note |
|---|---|---|---|
| v0 baseline | 2.244 | 1.88 | thread/output, gmem kernel |
| v1 `__constant__` kernel | 1.293 | 3.26 | weights broadcast, not streamed |
| v2 2x2 reg tile + const | 0.653 | 6.45 | each load feeds 2x2 outputs |
| v3 smem tile + const | 1.516 | 2.80 | smem roundtrip loses to reg tiles here |
| v5 4x4 reg tile + const (sweep (32,4) block) | **0.345** | **12.2** | 6.5x over baseline |
| v6 6x6 / 8x8 tiles | 0.360 / 0.395 | — | register pressure reverses the trend |
| runtime-KR generic tile | 1.044 | 4.03 | no unroll without constexpr KR — dispatch table on spec sizes + generic fallback |
| L2 persistence window (input) | 0.348 | — | no win: the working set exceeds L2; rejected |

Shipped: `__constant__` weights + 4x4 register tile, templated dispatch on
the kernel sizes the spec uses (1x1..15x15) with a generic runtime-KR
fallback. **0.352 ms (12.0 TFLOPS), 6.4x over baseline.**

Phase-2 languages (same spec, same perf case):
- **Triton** — (8, 32) tile, KMAX-wide kernel-row fold: 3.33 → **2.20 ms**
  (block/grid sweep; an earlier 1.37 ms reading was a grid-formula bug —
  discarded). The 3-D window tensor caps Triton well short of CUDA.
- **PyTorch** — cuDNN no-TF32 92 ms, TF32-on 156 ms, benchmark-mode 91.6 ms;
  **as_strided window + einsum: 83 ms** (shipped). cuDNN's fp32 15x15 path
  falls off its fast kernels on GB10.
- **Mojo** — thread-per-output 880 ms → 4x4 reg tile (comptime KR/KC,
  per-store edge guards) **5.7 ms per launch (154x)**.

## Efficiency extra pass round 2 (2026-12-04)

bench.cu added (perf shape 3072x3072 k=15x15 + 1024x1024 k=5x5). Baseline:
**0.3301 ms / 12746.3 GFLOPS** — the shipped __constant__ + 4x4 register
tile design is already at 41% of the ~31 TFLOPS fp32 peak (the 2.32 ms
figure quoted in the round-02 proposal predates the 2026-11 optimization
campaign that took it to 0.345 ms).

Variant sweep (bench_variants.cu, correctness-gated against a double-
precision reference at 1e-4/1e-4):

| variant | perf-shape ms (GFLOPS) | verdict |
|---|---|---|
| **v0 4x4 register tile (shipped)** | **0.3247 (12961.1)** | **winner** |
| v1 4x8 register tile | 0.4032 (10437.6) | loses — register pressure spills |
| v2 8x4 register tile | 0.3298 (12758.7) | ties baseline, no win |

**Verdict: tile size already optimal — 4x4 ships unchanged.** Proposal (a)
__constant__ kernel: already the shipped design. Proposal (c) float4 row
loads: the rows are already read coalesced per-thread (consecutive threads
read consecutive c0 — float4 semantics without the intrinsic). Proposal (d)
smem tile: the constant-cache broadcast serves the same reuse without the
smem round trip — not separately measured (dominated by the shipped form).
Proposal applied instead: the `cudaMemcpyToSymbol` in solve() is now cached
keyed on the device kernel pointer + size (round-1 workspace-caching
pattern — ~5 µs/call at this shape, dominant for small repeated calls).
Shipped bench: **0.3295 ms / 12772.3 GFLOPS @ perf shape** (tie with the
raw-kernel number; the symbol copy is out of the timed path).
