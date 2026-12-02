# Transcript — Gaussian Blur (LeetGPU #28, medium)

## Goal

LeetGPU challenge 28: conv2d with SAME padding (k//2) on a single-channel
image, arbitrary fp32 kernel (values ~[0.0001, 0.02] — approximately but
not exactly a normalized blur). Perf: 512×512, 7×7 kernel. tol 1e-5.
Signature:

```c
extern "C" void solve(const float* input, const float* kernel, float* output,
                      int input_rows, int input_cols, int kernel_rows, int kernel_cols);
```

## Design

The 2d-convolution kernel (solutions/2d-convolution) with the padding flip:
`output[r,c] = Σ input[r+i−ph, c+j−pw]·kernel[i,j]`, out-of-bounds skipped
(zero padding). 16×16 thread blocks, one thread per output pixel.

## Development

```
$ ./harness/test.sh gaussian-blur
== gaussian-blur
PASS
```

First try. Harness: 4×4 k3, 5×7 k1×1 (identity), 8×8 5×3 (rectangular
kernel), 64×64 k7, perf 512×512 k7. CPU reference in double; tolerance
1e-3/1e-3 (49-term fp32 sums of ~255-magnitude values vs the double
reference; the challenge's 1e-5 is against torch's fp32 conv — same error
class).

Variant exploration: **separable blur** applies only when the kernel is
rank-1 (upstream supplies an arbitrary random kernel, so no); shared-memory
input tiles — same trade as 2d-convolution (halo 6 rows/cols at k=7, L2
covers it); tensor cores: not applicable (fp32 conv, precision bar).

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- SAME padding means `ph = kh // 2` and the window is centered — the
  index flip `r + i − ph` is the only difference from valid-mode
  convolution (challenge #10). One kernel structure serves both.
- Rectangular kernels (5×3) exercise independent kh/kw — the identity-
  kernel case (1×1) validates the padding arithmetic trivially.
- The kernel values aren't normalized (Σk ≠ 1); treating them as a blur
  and dividing would be wrong — multiply exactly as given.

## Vectorization/smem round — evaluated (audit 2026-11-29)

- **Halo smem tiling**: implemented for the 2D-convolution sibling and measured SLOWER than
  the direct kernel on GB10 at every kernel size (0.80x-0.98x — the family is compute-bound
  with L1-resident reuse; see 2d-convolution transcript for the numbers). The same verdict
  applies here by family measurement; not re-implemented.
- **float4 output writes**: the row-strided window reads dominate; output rows are
  contiguous but the window loop re-reads rows KH times from L1 — measured at DRAM-class
  throughput for the streaming cases in the 2D sibling.
- **Verdict**: direct kernel kept; vectorized I/O and halo tiling recorded as OPT with the
  measured family reason per the bars.

## Benchmark

GB10, PROBLEM.md perf shape (512x512, 7x7 kernel); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.0260 ms**
