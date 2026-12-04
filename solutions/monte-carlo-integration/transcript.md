# Transcript — Monte Carlo Integration (LeetGPU #35, medium)

## Goal

LeetGPU challenge 35: `result = (b−a) · mean(y_samples)` — the samples are
pre-drawn; the kernel is a mean reduction scaled by the interval. N=10M
(perf), y in [−1000,1000), a=−10, b=10. tol atol=rtol=0.01 (loose — the
*estimator* has sampling noise; the reference is a plain mean of the given
samples). Out pre-zeroed. Signature:

```c
extern "C" void solve(const float* y_samples, float* result, float a, float b, int n_samples);
```

## Design

The dot-product reduction skeleton (float4 + warp shuffle + warp-leader
atomicAdd — the benchmarked winner, see solutions/dot-product/transcript.md)
summing y instead of x·y, then a 1-thread kernel multiplies by (b−a)/N.
No RNG on the GPU: the challenge supplies the samples, so the "Monte Carlo"
part is naming, not kernel work.

## Development

```
$ ./harness/test.sh monte-carlo-integration
== monte-carlo-integration
PASS
```

First try. Harness: N ∈ {1, 4, 1000, 10M} with varying (a, b) and value
ranges; CPU reference in double; tolerance 0.01 + 0.01·|ref|.

Variant exploration: identical reduction class to dot-product/MSE — ranking
carried by cross-reference (float4 256 GB/s > shuffle 243 > tree 239). The
final scale-by-(b−a)/N is folded into one multiply after the sum; folding
it per-thread would add N multiplies for zero benefit. Tensor cores: not
applicable (pure reduction).

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Recognizing that a "Monte Carlo" challenge with supplied samples is just
  a mean keeps the kernel honest: no RNG to reproduce, no seed handling.
- The 0.01 tolerance is about the estimator's statistical error at N=10M
  (σ/√N scale), not fp accuracy — the fp32 mean of 10M values in [−1000,
  1000) has magnitude ~0.6 relative error far below that.
- Skeleton reuse: third problem (dot-product → MSE → this) using the same
  benchmarked reduction; each reuse is recorded in its transcript with the
  cross-reference rather than a redundant re-bench.

## Vectorization round (audit 2026-11-29)

- Already vectorized: float4 loads in the mean-reduction kernel (`N4 = N/4` path with a
  scalar tail kernel for the ragged remainder) + warp-shuffle reduce + warp-leader
  atomicAdd — the standard reduction skeleton.
- **Checklist**: vectorized I/O ✓ (float4 + tail); warp shuffles ✓; coalescing ✓.

## Efficiency extra pass round 4 (2026-12-04)

bench.cu added (perf shape n_samples = 10,000,000). Baseline: **0.1441 ms
/ 277.5 GB/s** — above the nominal 273 GB/s single-stream ceiling (the
40 MB stream is L2-warm across bench reps).

Variant sweep (bench_variants.cu):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (cap 1024 + 1-thread finalize) | 0.1393 (287.2) | baseline |
| v1 no finalize (scale deferred) | 0.1390 (287.7) | flat — the finalize launch is ~0.3 µs, noise |
| v2 cap 512 | 0.1392 (287.4) | flat |
| v3 cap 4096 | 0.1381 (289.6) | flat |

**Verdict: documented no-go.** The kernel is a single-stream mean
reduction at the DRAM wall. RNG audit (proposal b): N/A by design — the
problem statement delivers PRE-DRAWN samples (`y_samples` is an input);
there is no per-thread RNG state, no curand, no sampling kernel. The
reduction is the dot-product-winner skeleton (float4 + shuffle +
atomic tail), which rounds 1/3 already established as not the limiter.
ILP/persistent variants (c/d): the grid-stride loop already covers any
sample count with 1024 blocks; a persistent form is the same loop with a
smaller grid — measured flat via the cap sweep. Kernel unchanged.
