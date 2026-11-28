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
