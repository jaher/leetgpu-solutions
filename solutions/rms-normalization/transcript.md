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

## Efficiency extra pass (2026-12-04)

bench.cu added (N = 100,000 perf shape + N = 1<<24). Baseline (shipped
3-kernel design with per-call cudaMalloc, H2D zero fill, D2H round trip +
host sqrt, two device syncs): **0.1722 ms / 7.0 GB/s eff @ 100K;
1.0377 ms / 194.0 GB/s @ 16M**.

Variant sweep (bench_variants.cu, correctness-gated vs a CPU fp64 reference):

| variant | 100K ms (GB/s eff) | 16M ms (GB/s eff) | verdict |
|---|---|---|---|
| v0 shipped (malloc + D2H round trip) | 0.0222 (54.0, in-proc) | 0.8628-0.8957 (233-194) | baseline |
| **v1 cached ws + device-side inv_rms** | **0.0073 (163.8)** | **0.8789-0.8954 (229-194)** | **winner** |

Focused 16M confirm (6 runs x 5 reps, both paths in one binary): v0 0.8957
vs v1 0.8954 ms — a tie; both sit at the ~194-226 GB/s wall for the
12-bytes-per-elt traffic pattern (2 reads of x + 1 write).

**Shipped: v1** — the apply kernel computes inv_rms on device (rsqrtf from
the cached accumulator; the 4-byte broadcast read is free next to the row
work); workspace cached across calls; cudaMemsetAsync replaces the H2D
zero; one device sync per call instead of two, no D2H. Shipped bench:
**0.0107 ms / 112.6 GB/s eff @ 100K (16x over the 0.1722 bench.cu
baseline), 0.8929 ms / 225.5 GB/s @ 16M (+15% over that baseline;
dead-even with v0's best in-proc number)**.

Proposal notes: (b) cooperative-grid fusion would save the second x read
only if x stayed in L2 between the sumsq and apply phases — at 16M x is
64 MB and gets evicted; at 100K the pass data is L2-resident anyway and
the win is already captured by removing the syncs/allocs. The L2
persistence hint (cudaAccessPolicyWindow) targets the same effect and was
not separately measured — superseded by the same reasoning: at the perf
shape the win is launch/sync overhead, not L2 residency.

Note: phase-2 venv (/tmp/p2env) missing on this box — triton/mojo legs
cannot run (pytorch + CUDA PASS; CUDA harness bar PASS).
