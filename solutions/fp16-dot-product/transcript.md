# Transcript — FP16 Dot Product (LeetGPU #58, medium)

## Goal

LeetGPU challenge 58: dot product of two fp16 vectors with **fp32
accumulation**, fp16 output: `result = fp16(Σ fp32(A[i])·fp32(B[i]))`.
N up to 100M (perf). tol atol=rtol=0.05 (fp16 output quantization).
Signature:

```c
extern "C" void solve(const half* A, const half* B, half* result, int N);
```

## Design

The fp32 dot-product winner adapted to fp16 inputs: `__half2` pairs give
the float4-equivalent 4-element vector loads (half2 × 2 = 4 halves per
iteration), `__half22float2` converts, fp32 FMA accumulation, warp-shuffle
reduce, warp-leader `atomicAdd` into a private fp32 accumulator, and a
1-thread kernel converts the fp32 sum to fp16 output.

## Development

```
$ ./harness/test.sh fp16-dot-product
== fp16-dot-product
PASS
$ ./harness/multiarch.sh fp16-dot-product
== fp16-dot-product: sm_90 OK
== fp16-dot-product: sm_100 OK
```

First try. Harness: N ∈ {1, 2, 3, 16, 1000, 100k, 100M}; odd N exercises
the scalar tail; CPU reference in double; tolerance 0.05 (fp16 rounding of
the final value ~1e-3 relative at these magnitudes, well inside).

Variant exploration (per PERFORMANCE.md): the fp32 skeleton's ranking
carried by cross-reference (dot-product transcript: float4 256 GB/s >
shuffle 243 > tree 239); here the vector width is half2 (4 B/elem vs 8 B
pair) — same 2× instruction reduction. **Tensor cores** (HMMA dot as a
1×N GEMM): rejected — fragment overhead for a rank-1 reduction and the
accumulator would be fp32 anyway; the kernel is bandwidth-bound at 200 MB
(fp16 in) for the perf shape. Evidence: same access class as the fp32
bench where vectorized streaming saturated practical bandwidth.

## Teaching pass

- fp32 accumulate is the contract: accumulating in fp16 would lose ~1e-2
  relative over 100M terms — two orders above the fp16 output quantization
  the 0.05 tolerance is meant for.
- `__half22float2` before multiply keeps the math in fp32; `__hmul2` would
  compute in fp16 (different rounding, likely still inside 0.05 but off
  contract).
- The final fp16 conversion is one kernel on one value — cheaper than a
  device-side round trip through fixed-point tricks.

## Efficiency extra pass round 5 (2026-12-05)

bench.cu added (perf shape N = 100,000,000 per the header comment and
PROBLEM.md). Baseline: **1.5540 ms / 257.4 GB/s** — 94% of the ~273 GB/s
two-stream DRAM ceiling (200 MB of fp16 reads).

Variant sweep (bench_variants.cu; result gated by determinism across
variants — all produce the identical fp16 dot):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (per-call malloc + sync H2D + finalize) | 1.5513 (257.9) | baseline |
| v1 cached acc32 + memsetAsync | 1.5536 (257.5) | flat |
| v2 cap 512 | 1.5845 (252.4) | loses |
| v3 cap 4096 | 1.5066 (265.5) | +3% (noise-level) |

**Verdict: no perf win at the perf shape — documented no-go with one
hygiene fix shipped.** Unlike the small-shape cases (softmax 9.5x, rms
16x, prefix-sum 9.6x — all at N <= 50M-but-small-footprint or
launch-bound), here the per-call malloc/memcpy (~0.2 ms class) is small
next to the 1.55 ms DRAM-bound read, and the kernel already sits at 94%
of the wall. Shipped anyway: the accumulator is now a cached static
buffer zeroed with cudaMemsetAsync (removes the per-call cudaMalloc +
synchronous H2D memcpy — the 4th instance of the pathology class,
hygiene-clean with zero risk; re-measured 1.5593 ms, within noise).
Proposal (c): the 1-thread finalize stays — folding the fp32->fp16
convert into the last block needs grid-wide ordering the atomic tail
cannot provide cheaply. Spec note honored: fp32 accumulation kept (no
HFMA2 fp16 accumulation).
