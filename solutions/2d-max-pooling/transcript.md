# Transcript — 2D Max Pooling (LeetGPU #42, medium)

## Goal

LeetGPU challenge 42: max_pool2d on NCHW fp32 with kernel_size × kernel_size
windows, stride, zero padding. `H_out = (H+2p−k)//s + 1`. Perf shape:
N=4, C=64, H=W=256, k=3, s=2, p=1. tol 1e-5 (max is exact). Signature:

```c
extern "C" void solve(const float* input, float* output, int N, int C, int H, int W,
                      int kernel_size, int stride, int padding);
```

## Design

One thread per output element, grid-stride over N·C·H_out·W_out. Each thread
walks its k×k window; out-of-bounds (padding) positions are skipped with
`continue`, which implements −inf padding for free (a skipped position can
never win the max — unless the whole window is padding, impossible since
H_out ≥ 1 means every window touches ≥1 real element).

The flat index decodes as w_out → h_out → c → n (fastest last), so adjacent
threads write adjacent output addresses — coalesced stores; the input reads
within a window row are contiguous along W.

## Development

First try passed:

```
$ ./harness/test.sh 2d-max-pooling
== 2d-max-pooling
PASS
```

Harness shapes: 1×1×4×4 k2/s2/p0 (deterministic), k3/s1/p1 (padding path),
2×3×8×8, odd dims 7×5 k3/s2/p1 (ragged windows), and the perf shape. CPU
reference walks the same windows with explicit bounds checks.

Variant exploration (per PERFORMANCE.md): shared-memory staging of the
input tile was considered and rejected — for k=3 windows the halo is 2·H_out
extra rows and each input element is read at most ⌈k/s⌉² ≈ 4 times at s=2;
the L2 already serves those re-reads and the kernel is output-bound at the
perf shape. Tensor cores: not applicable (max, not multiply-add).
Vectorization: the window walk's data-dependent bounds defeat float4 in the
general case; the interior (no-padding) fast path could use it — recorded
as the known optimization, not taken (correctness-first pass).

## Verification

sm_90 / sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Skipping out-of-bounds positions IS −inf padding for max: the identity
  element of max is −inf, so "don't look" == "look at −inf". (For avg-pool
  the same trick would be WRONG — you'd need 0s AND a divided count.)
- The index decode order (fastest dimension last) is what makes stores
  coalesced; get it wrong and the kernel is store-bound for no reason.
- Window walks generalize to conv/avg-pool/pooling family — this kernel is
  the template for #28 gaussian-blur and #10/#11 convolutions already done.
