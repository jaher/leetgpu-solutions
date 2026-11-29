# mean-squared-error — Triton transcript

## Goal

LeetGPU #27 (medium), phase 2, Triton path: `mse[0] =
mean((p − t)²)` fp32 on the GB10 (sm_121), N up to 50M. atol=1e-5,
rtol=1e-4 (loose rtol because fp32 partial-sum order over 50M terms
drifts ~1e-5 relative — the challenge's own comment says so).

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Two kernels (the dot-product template): fused per-block (diff²) sums
into partials (one load pass over both inputs), one-block reduce into
mse, then `mse /= n` host-side.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton mean-squared-error` → PASS (7
cases: fixed patterns incl. ±1e3 cancellation, 1023/4096/50M random,
1e-5/1e-4 tolerance).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton fused sqsum | 1.668 ms | 240 GB/s |
| pytorch composed (sub, mul, mean, item) | 5.217 ms | 77 GB/s |
| CUDA two-per-thread tree (phase-1, 32M) | — | ~240 GB/s |

## Teaching pass

- Fusing diff→square→sum into one kernel avoids two intermediate
  tensors — 3.1× over the composed torch chain at 50M.
- The rtol=1e-4 (vs the usual 1e-5) is the challenge acknowledging
  partial-sum order; the partials scheme's deterministic tree is well
  inside it.
