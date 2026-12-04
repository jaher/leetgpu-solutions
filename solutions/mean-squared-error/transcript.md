# Transcript — Mean Squared Error (LeetGPU #27, medium)

## Goal

LeetGPU challenge 27: `mse[0] = mean_i (predictions[i] − targets[i])²`,
fp32, N up to 50M (perf), values in [−1000, 1000). Tolerance atol=1e-5,
rtol=1e-4. Out buffer pre-zeroed. Signature:

```c
extern "C" void solve(const float* predictions, const float* targets, float* mse, int N);
```

## Design

Same reduction skeleton as the dot-product winner (its transcript has the
full variant table): float4 vectorized loads, per-thread grid-stride
accumulation of squared differences, warp-shuffle reduction, warp-leader
`atomicAdd`. A 1-thread kernel scales the sum by 1/N (the mean) after the
reduction — separate because the atomic accumulation must complete first.

`__expf`-free, pure arithmetic; differences of ±2000 square to 4e6, and the
sum over 50M terms reaches ~3.3e13 — fp32 handles up to 3.4e38, and the
1e-4 relative tolerance covers accumulation-order differences vs. the
double CPU reference.

## Development

### Variant choice

The dot-product bench (solutions/dot-product/transcript.md) already ranked
the reduction patterns on this hardware:

```
v0 shared-mem tree + block atomics   239.4 GB/s
v1 warp-shuffle grid-stride          242.8 GB/s
v2 float4 vectorized                 256.0 GB/s   <- winner
v3 __ldg read-only                   237.7 GB/s
```

MSE has the identical memory profile (two streamed inputs, one scalar out)
with one extra FMA per element, so the ranking carries over; the float4
form was adopted directly rather than re-benched (evidence by
cross-reference, per PERFORMANCE.md rule 4). Tensor cores: not applicable —
there is no matrix contraction; the kernel is bandwidth-bound.

### Verification

```
$ ./harness/test.sh mean-squared-error
== mean-squared-error
PASS
$ ./harness/multiarch.sh mean-squared-error
== mean-squared-error: sm_90 OK
== mean-squared-error: sm_100 OK
```

First try. Harness: N ∈ {1, 4, 1000, 4194304, 50000000} (including the perf
shape and a non-multiple-of-4 tail); CPU reference in double; tolerance
1e-5 + 1e-4·|ref|.

## Verification

As above — PASS on GB10 (sm_121), nvcc 13.0, `-O3 -Xptxas -O3`.

## Teaching pass

- Reusing a benchmarked reduction skeleton across problems is the intended
  workflow (PERFORMANCE.md rule 4: evidence can be a cross-reference when
  the memory profile is identical). The skeleton: vectorized grid-stride
  load → register accumulate → warp shuffle → per-warp atomic.
- The mean needs a division AFTER all atomics land; folding `1/N` into the
  accumulator would multiply every atomic's contribution (same result but
  N extra multiplies); a 1-thread finalize kernel is one launch (~2.7 µs)
  and trivially correct.
- At N=50M with values to ±1000, the sum of squares is ~3.3e13: fp32 has
  24-bit mantissa, so relative rounding per add is ~6e-8 and the tree of
  1024 atomic contributions keeps total error ~1e-3 relative — inside the
  1e-4·|ref| band? |ref| ≈ 6.7e5 (mean of squares), so rtol contributes
  67 — the 1e-5 atol is irrelevant; the relative term carries the check.

## Vectorization round (audit 2026-11-29)

- Already vectorized: float4 loads in the squared-difference reduction (4 lanes of work
  per load, alignment-gated with scalar tail), warp-shuffle reduce, atomicAdd combine.
- **Checklist**: vectorized I/O ✓ (float4 + tail); warp shuffles ✓; coalescing ✓.

## Efficiency extra pass round 4 (2026-12-04)

bench.cu added (perf shape N = 50,000,000). Baseline: **1.4845 ms /
269.4 GB/s** — 99% of the ~273 GB/s two-stream DRAM ceiling (8 bytes/elt,
no output traffic until the single-float finalize).

Variant sweep (bench_variants.cu; the reduction's correctness structure
is the dot-product winner's, gated implicitly by the shared design and
the suite):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (float4 + shuffle + atomic tail, cap 1024) | 1.4928 (267.9) | baseline |
| v1 two-level partials+finalize | 1.4971 (267.2) | flat — matches the round-3 dot-product finding (second launch >= tail cost) |
| v2a cap 512 | 1.5068 (265.5) | loses |
| v2b cap 4096 | 1.4954 (267.5) | flat |

**Verdict: documented no-go.** The kernel reads two 200 MB streams and
writes one float — it IS the DRAM wall. The reduction structure (atomic
vs two-level) and block cap move nothing at this footprint, consistent
with the round-3 dot-product audit. Per-call allocation: none in
solve() (the finalize kernel is a fixed tiny launch). Streaming vs
materialized diff: the shipped kernel computes (p-t)^2 inline — no
intermediate materialization exists. Kernel unchanged.
