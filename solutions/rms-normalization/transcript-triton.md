# rms-normalization — Triton transcript

## Goal

LeetGPU #50 (medium), phase 2, Triton path: GLOBAL 1-D RMSNorm
(`rms = sqrt(mean(x²) + eps)`, `out = gamma·x/rms + beta`) fp32 on the
GB10 (sm_121). atol=rtol=1e-5. Perf N=100k.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Three kernels (partials scheme): per-block sum-of-squares, one-block
reduce, then the normalize pass with the scalar rms and gamma/beta args.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton rms-normalization` → PASS (7
cases: [1..4], N=1, zeros with beta=0.5, ±1e3/±1e-3 magnitudes,
1023/4096/100k random, 1e-5).

## Benchmarks (GB10, sm_121; N=100k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton 3-kernel | 0.0253 ms | 32 GB/s |
| pytorch composed | 0.0304 ms | 26 GB/s |
| CUDA two-pass (phase-1) | — | ~150 GB/s (N=1M shape) |

At N=100k (400 KB) the kernel is launch-bound — 3 launches ≈ 25 µs;
both paths are latency-dominated.

## Teaching pass

- gamma/rms folds into ONE scalar multiplier before launch — the
  normalize pass is a pure mad (x·k + beta).
- Small-N reductions are launch-bound; the partials scheme's extra
  launches cost more than the compute.
