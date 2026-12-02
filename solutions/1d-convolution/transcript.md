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
