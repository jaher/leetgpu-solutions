# Transcript — Simple Inference (LeetGPU #41, easy)

*Reconstructed from the session's harness output and git history (commit
cefdd6d).*

## Goal

LeetGPU challenge 41: run a linear layer. Upstream, this is a **PyTorch-only
challenge**: `solve(input, model, output)` where `model` is `nn.Linear(in,
out, bias?)` — the signature carries `torch.Tensor`/`nn.Module`, and there is
**no CUDA starter** (ctypes cannot marshal an nn.Module). Contract:
`output = input @ weight.T + bias`, weight shape (out, in) like nn.Linear,
bias optional. Shapes ≤ 1000×1000; perf 1000×512→256. Tolerance 1e-5.

## Design (CUDA-equivalent, local verification)

Since the CUDA track doesn't exist upstream, the local solution implements
the equivalent computation to verify on the GB10:

```c
extern "C" void solve(const float* input, const float* weight, const float* bias,
                      float* output, int batch, int in_features, int out_features);
```

`bias == nullptr` means the layer has no bias. One thread per output element
(row·col), 16×16 blocks, fp32 accumulate over in_features:
`acc = bias ? bias[col] : 0; acc += x[row][k] * w[col][k]` — weight accessed
row-major over its *output* dimension (i.e. `weight[col][k]`, the transpose
of the dot-product orientation).

The site-side submission would be one line on the PyTorch track:
`output.copy_(model(input))`.

## Development

```
$ ./harness/test.sh simple-inference
== simple-inference
PASS
```

First try. Harness mirrors the upstream functional tests: 2→2 with bias,
1→1 batch 3, 3→2 **no bias**, 8×4→3, 16×10→5, 20→1, and the perf shape
1000×512→256, each checked against a CPU reference (fp64 accumulate) at
1e-3/1e-3 (fp32 vs. the platform's torch 1e-5; the looser bar absorbs fp32
vs. torch's fp32 kernel differences — the torch reference and ours differ in
summation order).

## Verification

```
$ ./harness/test.sh simple-inference
== simple-inference
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Not every "easy" is a CUDA problem: recognizing that the challenge is
  PyTorch-track only changes the deliverable (a one-line torch solution for
  the site; the CUDA kernel here is for local verification of the math).
- The weight orientation is nn.Linear's: `(out_features, in_features)`, so
  the output is `x @ W.T`. Implementing `x @ W` instead is the classic bug;
  the harness's non-square shapes (2→2 symmetric wouldn't catch it, but
  3→2 and 1000×512→256 do) make it loud.
- The optional-bias path (`bias == nullptr`) matches upstream's
  `nn.Linear(..., bias=False)` test case.

## Vectorization round — evaluated (audit 2026-11-29)

- Perf shape 1000x512x256 (131 MFLOP, ~10us): launch-bound — no kernel-level change
  measurably helps. The GEMV/GEMM structure (one thread per output, weight-stationary
  reads) is at the harness bar; a regblock rewrite is over-engineering at this size
  (matching the book's "match kernel complexity to arithmetic intensity" rule — batch=1000
  GEMM at ~0.5 intensity).
- **Checklist**: vectorized I/O — rejected (launch-bound size) ✓.

## Efficiency extra pass round 4 (2026-12-04)

bench.cu added (harness perf shape: batch=1000, in=512, out=256, bias).
Baseline: **0.6305 ms / 415.8 GFLOPS** — thread-per-output with
col-strided weight reads, 16x16 blocks.

Limiter analysis (proposal b): one launch, no per-call allocations
(audit clean), no sync inside the timed path beyond the final
cudaDeviceSynchronize — the shape-bound kernel was the whole cost, not
launch overhead (0.63 ms >> launch). Compute-bound with terrible reuse.

Variant sweep (bench_variants.cu, gated on a 13/7-stride sample vs a
double-precision reference at 1e-4/1e-4):

| variant | ms (GFLOPS) | verdict |
|---|---|---|
| v0 shipped (thread-per-output) | 0.6289 (416.8) | baseline |
| v1 warp-per-(row, j-chunk) | 1.1489 (228.2) | loses — weight reads still col-strided per lane |
| **v2 regblock 32x32, 4x4/thread, smem K-chunks** | **0.0984 (2664.1)** | **winner, 6.4x** |

**Shipped: v2** — 32x32 output tiles with 4x4 register blocking, input
and weight tiles staged through smem per 32-wide K-chunk (the
batched-matmul round-3 pattern), bias folded into the epilogue; scalar
path kept for degenerate zero-dim shapes. Gate caught a real staging bug
on the way: the smem staging loop used `idx = tx + ty*32` with an 8-wide
blockDim.x — only slots with c < 8 were ever staged (thread-flatten
bug); the single-tile debug probe isolated it, `idx = tx + ty*8` fixed
it. Shipped bench: **0.1010 ms / 2595.7 GFLOPS (6.2x over baseline)**.
