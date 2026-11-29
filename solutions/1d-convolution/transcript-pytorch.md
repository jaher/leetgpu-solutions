# 1d-convolution — PyTorch transcript

## Goal

LeetGPU #9 (easy), phase 2, pure-torch path: cross-correlation VALID on
the GB10; `solve(inp, k, out, isz, ksz)` fills `out`. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

`F.conv1d(inp.view(1,1,-1), k.view(1,1,-1))` — the library's conv path
(im2col GEMM internally); `out.copy_(res.view(-1))` fills the buffer.

## Development

Single pass. The einsum reference (`windows.unfold` + einsum) would
materialize a (1.5M × 2047) view — 12 GB of traffic per pass; conv1d is
the sane library call.

## Verification

`python3 harness/test_phase2.py pytorch 1d-convolution` → PASS (5
cases, 1e-4).

## Benchmarks (GB10, sm_121; input 1.5M, kernel 2047, 10-run mean)

| variant | time | throughput |
|---|---|---|
| triton BLOCK=512 | 2.049 ms | 2.99 TFLOPS |
| F.conv1d — kept | 23.05 ms | 0.27 TFLOPS |

## Teaching pass

- The library conv is 8.5× slower than a direct kernel at this shape —
  im2col's 2047-wide materialization is pure overhead for 1-channel 1-D.
- Reference `unfold + einsum` is another 12 GB/pass worse — never use it
  as anything but a correctness oracle at small sizes.
