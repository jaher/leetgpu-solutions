# layer-normalization — Triton transcript

## Goal

LeetGPU #113 (medium), phase 2, Triton path: row-wise LayerNorm over C
(biased var), gamma/beta affine — input (N, C) fp32, C up to 512.
atol=rtol=1e-4. Perf N=65536, C=512.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One program per row: BLOCK ≥ C loads the row once, `tl.sum` for the
mean, centered second moment for the biased var, rsqrt normalize,
affine, store — a single read+write pass over the (N, C) tensor.

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton layer-normalization` → PASS (6
cases: the statement rows, N=1, zeros/±1e3 magnitudes, 64×32, odd
1000×257, and the 65536×512 perf shape, 1e-4).

## Benchmarks (GB10, sm_121; N=65536, C=512, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.layer_norm (torch native) | 1.177 ms | 228 GB/s |
| triton row-per-program | 1.186 ms | 226 GB/s |
| pytorch chain | 7.040 ms | 38 GB/s |

226 GB/s — at the streaming peak, tied with the library kernel; the
eager chain (mean/var/normalize/affine as separate kernels) is 6×.

## Teaching pass

- One-pass LayerNorm: the row stays in registers between the stats and
  the normalize — the eager chain's 4 kernels + 3 intermediates collapse
  into one.
- E[x²] − mean² gives the biased var from the same load pass.
- The library F.layer_norm is exactly as fast as the custom kernel —
  this op is fully solved at the memory-system level.

## Per-exercise suite

`tests/run_exercise.sh layer-normalization` verifies this exercise across CUDA + all three phase-2 languages in one command (see TASK.md).
