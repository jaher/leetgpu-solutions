# Transcript — Causal Depthwise Conv1d (LeetGPU #90, medium)

## Goal

Causal depthwise 1D convolution: `output[b,l,d] = bias[d] + Σ_k weight[d,k] ·
x[b, l−(K−1−k), d]` with x zero-padded left by K−1 (weight flipped so
weight[d,K−1] taps the oldest position — the upstream reference flips the
kernel explicitly before F.conv1d). x (B,L,D), weight (D,K), bias (D).
tol 1e-4. Perf shape: B=8, L=2048, D=4096, K=4 (67M outputs).

## Design

One thread per output element group:

- **v2 (shipped)**: float4 — each thread computes 4 channels of one (b,l)
  position. Channels are the contiguous dimension, so x/bias/weight float4
  reads coalesce; the 4 weight loads per tap come from a 64KB weight matrix
  that sits in L1/L2.
- Fallback scalar kernel for D % 4 != 0 (small test shapes with odd D).
- Causality: tap k of position l reads x[l + k − (K−1)] when ≥ 0 — no
  padding buffer needed, just the guard.

## Development

1. Wrote both kernels; cleaned up a leftover confused index expression in
   the float4 path before first build (x position stride is D floats =
   D/4 float4s within a batch — `xbase4[src * nd4 + d4]`).
2. First harness run: **PASS** all 11 cases (handmade example, K=1,
   L<K partial outputs, zeros, negatives, pow2 and non-pow2 sizes,
   realistic (2,256,128,4)).

## Verification

```
$ ./harness/test.sh causal-depthwise-conv1d
== causal-depthwise-conv1d
PASS
$ ./harness/multiarch.sh causal-depthwise-conv1d
== causal-depthwise-conv1d: sm_90 OK
== causal-depthwise-conv1d: sm_100 OK
```

## Benchmark (GB10, sm_121, B=8 L=2048 D=4096 K=4)

```
v1 scalar                          2.2878 ms  (234.7 GB/s)
v2 float4 (shipped)                2.2507 ms  (238.6 GB/s)
v3 float4 K=4 specialized          2.2417 ms  (239.5 GB/s)
v4 scalar + __ldg w/bias           2.3389 ms  (229.6 GB/s)
v1 vs v2 max diff: 0
```

- The op is bandwidth-bound: minimum traffic ≈ x once (268MB) + output once
  (268MB); the K=4 tap overlap is absorbed by L1/L2 (measured effective
  238 GB/s = 87% of the 273 GB/s DRAM peak — near-optimal for a random-
  access-permute-free pattern).
- float4 vs scalar: 1.7% — small because the scalar version's x reads were
  already coalesced across channels; the win is in fewer issued loads.
- K=4 full specialization: another 0.4% (noise-level; not kept — v2's loop
  handles any K and measures within 0.5%).
- __ldg: 2% SLOWER (weights were already L1-cached; the hint costs an
  instruction path).
- Shared-memory x tiling: not applicable — consecutive threads share x
  only along l (K-tap overlap), and that reuse is already captured by
  L1 (evidenced by the 87% of peak). WMMA: no matrix structure in a
  depthwise elementwise conv.

## Teaching pass

- **Causal conv as a correlation with a flipped kernel**: F.conv1d does
  cross-correlation; the causal left-pad plus explicit flip makes
  weight[d,k] tap position l−(K−1+k−K+1)... concretely `weight[d,K−1]` is
  the oldest tap. Getting the tap direction wrong (a classic bug) shows up
  as reversed outputs on asymmetric kernels — the handmade example with
  w=[1,0,−1] catches it.
- **Depthwise = no channel mixing**: each channel has its own K-tap filter,
  so the parallelization is trivially (b,l,d)-shaped; the only perf levers
  are coalescing (float4 over channels) and cache behavior of the K-tap x
  overlap.
- **87% of DRAM peak is the finish line** for streaming ops on GB10; below
  ~80% it's worth checking coalescing, above it you're done.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail and landed as an ALIGNMENT FALLBACK, not a
downgrade: the natural vectorization unit is the 4-channel group inside
one (b,l) row. When D % 4 != 0 (a) row bases in the (B,L,D) layout lose
16B alignment — float4 channel groups FAULT (misaligned address, verified
on the GB10 with a fused bulk+edge kernel, D=4095); (b) flat float4 groups
would straddle row boundaries where the 4 elements have different (b,l)
and cannot share the tap loop. So D % 4 == 0 always takes the float4 path
(the perf shape does; there is no N-shaped gate on the main workload) and
D % 4 != 0 takes the scalar kernel as a misalignment fallback — same class
as the misaligned-start branch of subarray-sum. Two in-kernel bugs were
found and fixed in the fused attempt (batch-base indexing for taps, edge
channel addressing) before the fault settled the design question.

Bench (perf shape B=8, L=2048, D=4096, K=4, shipped solve timed in
bench.cu): 2.517 ms (213 GB/s) vs the variant kernels 2.44-2.48 ms —
within noise of the v2 float4 variant it replaced. Harness PASS.
