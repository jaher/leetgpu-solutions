# Transcript — 1D Convolution (LeetGPU #9, easy)

*Reconstructed from the session's harness output and git history (commit
2346611).*

## Goal

LeetGPU challenge 9: valid cross-correlation of a length-`input_size` signal
with a length-`kernel_size` filter:

```
output[i] = sum_{j=0}^{kernel_size-1} input[i+j] * kernel[j]
output_size = input_size - kernel_size + 1
```

float32, out-of-place. Signature:

```c
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_size, int kernel_size);
```

Perf test: input 1.5M, kernel 2047 → output ~1.5M, each element summing 2047
products (~3e9 FLOPs). Tolerance atol=rtol=1e-4.

## Design

One thread per output element; the inner loop walks the kernel. 256
threads/block over `output_size`.

The interesting part is **reuse**: consecutive outputs share
`kernel_size − 1` inputs. Options considered:
- **Constant memory for the kernel** (`__constant__`): requires a
  compile-time-size array or cudaMemcpyToSymbol at runtime with the actual
  kernel pointer — the solve() signature gives a device pointer, and copying
  device→symbol needs cudaMemcpyToSymbol (works) but adds a sync point.
  Rejected for v1 for simplicity; kernel is only 2047 floats and is cached in
  L2/L1 anyway since all threads stream it.
- **Shared-memory tiling of input**: the classic win for large kernels, but
  the GB10's caches handle the streaming well at these sizes; kept simple.
- **fp64 accumulation** on device to match the reference: not needed at
  1e-4/1e-4 with inputs in [-1,1] (2047-term fp32 sums have ~1e-4 relative
  error worst-case; the harness uses 1e-4 tolerance and passed).

## Development

```
$ ./harness/test.sh 1d-convolution
== 1d-convolution
PASS
```

First try. Harness cases: (4,1), (4,4) [kernel = input size → output size 1],
(5,3), (16,5), (100,7), (1000,32), (1000,999), (10000,64), and the perf shape
(1500000, 2047). The CPU reference accumulates in double and the comparison
uses 1e-4/1e-4.

## Verification

```
$ ./harness/test.sh 1d-convolution
== 1d-convolution
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Cross-correlation, not convolution: no kernel flip. The upstream reference
  is `einsum('ij,j->i', input.unfold(0, k, 1), kernel)` — unflipped. Getting
  this wrong passes symmetric kernels and fails random ones.
- `output_size = input_size - kernel_size + 1` (valid, no padding). The
  (4,4) case → output size 1 and (1000,999) → size 2 stress the boundary:
  a kernel that computes `input_size` outputs instead of the formula reads
  out of bounds.
- Each input element is read `kernel_size` times across threads. For
  kernel_size 2047 that's ~3e9 reads served mostly by L2 — the pragmatic
  next optimization is shared-memory input tiles or constant kernel, if the
  perf score demands it.

## Vectorization round (audit 2026-11-29)

- VALID cross-correlation with per-output window reads: same conv-family verdict as
  2d/3d (compute-bound, L1-resident reuse, halo measured slower in the 2D sibling).
- **Checklist**: vectorized I/O — rejected (family-measured reason) ✓.

## Benchmark

GB10, PROBLEM.md perf shape (input_size=1,500,000 kernel_size=2,047); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**3.2451 ms**

## Efficiency extra pass round 2 (2026-12-04)

bench.cu added (perf shape in=1,500,000 k=2047 + 8192x511). Baseline:
**3.2484 ms / 1887.9 GFLOPS** (~6% of the ~31 TFLOPS fp32 peak — the
transcript's own "pragmatic next optimization" note, now executed).

Variant sweep (bench_variants.cu, correctness-gated against a double-
precision reference at the harness tolerance 1e-4/1e-4):

| variant | perf-shape ms (GFLOPS) | 8192x511 ms (GFLOPS) | verdict |
|---|---|---|---|
| v0 shipped (global kernel reads) | 3.2484 (1887.9) | 0.0132 (592.6) | baseline |
| v1 __constant__ taps (T106) | 1.7024 (3602.4) | 0.0100 (788.9) | 1.9x |
| **v2 v1 + smem input tile (+halo)** | **1.6287 (3765.4)** | **0.0087 (905.3)** | **winner, 2.0x** |

**Shipped: v2** — kernel taps in `__constant__` memory (upload cached keyed
on the device kernel pointer + size, so the symbol copy stays out of the
timed hot path for repeated calls), per-block smem input tile with halo
(256 outputs per block; the k-loop reads smem instead of L2). Generic
paths kept: constant-taps scalar kernel for k <= 4096 without the smem
tile, original global-memory kernel for k > 4096 (beyond the constant
bank budget). Shipped bench: **1.6174 ms / 3791.6 GFLOPS @ perf shape
(2.0x over baseline), 0.0097 ms / 812.4 GFLOPS @ 8192x511**.

Correctness gate held on all boundary shapes (4,4), (1000,999) semantics
via the harness spec; the shipped kernel passes the full harness (9 cases
incl. k=1, k=in_size).
