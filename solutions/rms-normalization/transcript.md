# Transcript — RMS Normalization (LeetGPU #50, medium)

## Goal

LeetGPU challenge 50: RMSNorm over a flat (N,) fp32 vector with **scalar**
gamma/beta: `rms = sqrt(mean(x²)+eps)`, `out = gamma·x/rms + beta`. Perf:
N=100k. tol 1e-5. Signature:

```c
extern "C" void solve(const float* input, float gamma, float beta, float* output,
                      int N, float eps);
```

## Design

Two kernels:

1. **Sum of squares** — the benchmarked reduction skeleton (float4 + warp
   shuffle + warp-leader atomicAdd; ranking carried from
   solutions/dot-product/transcript.md) into a private scratch accumulator.
2. **Apply** — grid-stride `gamma·x·inv_rms + beta` with `inv_rms`
   computed on the host from the downloaded scalar (one D2H of 4 bytes).

gamma/beta are fp32 *values* (not pointers) — signature difference from
batchnorm worth noting.

## Development

```
$ ./harness/test.sh rms-normalization
== rms-normalization
PASS
```

First try. Harness: N ∈ {1, 4, 1000, 100k}; CPU reference in double;
tolerance 1e-4/1e-4. The N=1 case: rms = sqrt(x²+eps), out = gamma·x/rms.

Variant exploration: single-kernel grid-sync fusion would save one launch
(~2.7 µs, quantified in solutions/prefix-sum/transcript.md) but requires
cooperative launch; at N=100k the reduction is ~0.05 ms, so the launch is
5% — recorded as considered-not-taken. Tensor cores: not applicable.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- RMSNorm vs batchnorm/layernorm: no mean-centering — one reduction (Σx²)
  instead of two. The scalar gamma/beta (vs per-channel vectors) is what
  makes the apply pass branch-free constant-coefficient.
- The host-side inv_rms computation is legitimate: one 4-byte D2H and a
  sqrt on CPU beats a device round-trip kernel for a single scalar.
- eps inside the sqrt (`sqrt(mean+eps)`) matches the reference — putting it
  outside (`sqrt(mean)+eps`) is a different function; the N=1 case where
  mean=x² is large doesn't distinguish them, but tiny-mean cases would.

## Vectorization round (audit 2026-11-29)

- Already vectorized: float4 row path with the HW%4 alignment gate (the gsize=147
  misaligned-crash lesson — vectors never span channels; scalar tail loop), rsqrtf,
  warp-shuffle sum-of-squares.
- **Checklist**: vectorized I/O ✓ (float4, HW%4 gate + scalar tail); warp shuffles ✓;
  rsqrtf ✓.
