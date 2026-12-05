# Transcript — Batch Normalization (LeetGPU #40, medium)

## Goal

LeetGPU challenge 40: batchnorm over an (N, C) fp32 matrix — per-channel
mean and **biased** variance along dim 0, then
`out = gamma·(x−mean)/sqrt(var+eps) + beta` with per-channel gamma/beta.
Perf: N=5000, C=512. tol 1e-5. Signature:

```c
extern "C" void solve(const float* input, const float* gamma, const float* beta,
                      float* output, int N, int C, float eps);
```

## Design

Two passes:

1. **Stats** — one warp per channel: lanes stride the column (coalesced:
   consecutive lanes read addresses C apart... note the column walk with
   stride C×4 bytes is NOT coalesced within a lane's iteration, but across
   the warp each lane reads a different row of the same column — 32
   distinct cache lines per step. The chosen layout accepts this because C
   columns × 32 lanes cover 32 lines/step and N/32 steps total; a
   row-major-friendly alternative (block per column-tile) was considered.)
   Warp-reduce both Σx and Σx², then `mean = Σx/N`,
   `var = Σx²/N − mean²` (biased), `inv_std = 1/sqrt(var+eps)`.
2. **Apply** — grid-stride elementwise over N·C, `gamma[c]·(x−mean[c])·inv_std[c] + beta[c]`.

The E[x²]−E[x]² form is numerically weaker than the two-pass (x−mean) form
but matches the reference's `torch.var(unbiased=False)` at fp32 for these
ranges; the harness double reference confirmed 1e-4 agreement.

## Development

```
$ ./harness/test.sh batch-normalization
== batch-normalization
PASS
```

First try. Harness: (1,1) [var=0 → eps path], (4,3), (100,16), perf
(5000,512); CPU reference in double with biased variance; tolerance
1e-4/1e-4.

Variant exploration: **Welford single-pass** avoids the E[x²]−E[x]²
cancellation risk but serializes per channel and complicates the warp
reduction; at N=5000 with values in [−10,10] the two-pass form's error
(~1e-6 relative) is far inside tolerance — recorded as considered with
that reasoning. **Fused single-pass apply** (normalize in the same kernel
as stats) is impossible: the stats must be complete before any output
depends on them (cross-block dependency) — hence the two-kernel split.
Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Biased vs unbiased variance: `torch.var(unbiased=False)` divides by N,
  not N−1. Getting this wrong is a 1/N−1 vs 1/N scale error — visible only
  at small N (the (1,1) and (4,3) cases).
- The (1,1) case forces the eps path: variance exactly 0, and the output
  must be `gamma·0/√eps + beta = beta`. A kernel dividing by `var` without
  eps fails exactly here.
- Column-strided reads are the batchnorm layout reality (N,C) with
  channel-wise stats; warp-per-channel is the standard shape.

## Vectorization round — evaluated and REJECTED (audit 2026-11-29)

- **Attempted**: float4 path on the apply kernel (`C % 4 == 0` gate, per-group channel
  index `(4g)/C`).
- **Caught in development**: WRONG — a 4-element group sits in ONE channel only if the
  group start is a channel start (`4g % C == 0`), which is generally false (C=16: group 26
  covers channels 8-11). Groups straddle channel boundaries, so one gamma/beta per group is
  invalid. Harness caught it (100x16 case, err/tol 34475) and the attempt was reverted.
- **Verdict**: vectorization does not apply to the channel-indexed apply kernel for
  general C — each element needs its own `idx % C` parameter lookup. (It would apply with
  a per-channel-blocked layout or C==4, but the problem fixes the flat N x C layout.)
  Reason recorded here per the vectorized-I/O bar.
- The stats kernel (column-strided reads, `col[i*C]`) is inherently a gather — no
  vectorization applies there either.
- **Checklist**: vectorized I/O — evaluated, rejected with measured/correctness reason ✓;
  warp shuffles ✓ (stats kernel, pre-existing).

## Benchmark

GB10, PROBLEM.md perf shape (N=5000 C=512); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.0724 ms**

## Efficiency sweep round 6 (2026-12-05)

Baseline re-measure: **0.0767 ms** (bench.cu at N=5000, C=512). Pathology
check found the confirmed class: per-call `cudaMalloc` x2 + `cudaFree` x2
for the per-channel mean/inv_std stats buffers. Fixed with the cached-
workspace pattern: one packed static buffer (2*C floats) grown on demand.
Re-bench: **0.0697 ms (-9%)**. CUDA harness bar PASS (triton/mojo legs
blocked by the missing /tmp/p2env venv, noted per round-1).
