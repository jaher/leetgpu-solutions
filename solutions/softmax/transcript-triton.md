# softmax — Triton transcript

## Goal

LeetGPU #5 (medium), phase 2, Triton path: GLOBAL 1-D softmax (one row
of N up to 500k) with max-subtraction, atol=rtol=1e-5, on the GB10
(sm_121). `solve(inp, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Four small kernels (the global reduction needs cross-block state):
1. per-block `tl.max` → `tl.atomic_max` into a scalar (max contention
   is negligible — only the true max wins);
2. per-block `exp(x − max)` partial sums → ONE STORE per block (no
   atomic);
3. one-block reduction of the ≤489 partials;
4. normalize: `exp(x − max) / s`.
Masked lanes load `other=-inf` so `exp(−inf)=0` keeps them out of the
sum (first draft used other=0.0 — 1021 phantom lanes each added
exp(0−m)≈0.05, inflating the sum 35×; caught by case 0).

## Development

Two iterations, both on the reduction scheme:
1. **Masked-lane contamination** (above): `other=0.0` in the expsum
   kernel poisons the sum for small n. Fixed with `other=-inf`.
2. **Atomic-sum contention**: the first working version had 489 blocks
   `atomic_add`-ing ONE address — 0.1197 ms at n=500k. The partials +
   one-block-reduce scheme measures 0.0286 ms (4.2×). Contention on a
   single fp32 address serializes 489 updates; storing 489 partials and
   reducing them in one block is effectively free.

## Verification

`python3 harness/test_phase2.py triton softmax` → PASS (10 cases:
[1,2,3], zeros, 1e-6 magnitudes, [10,15,20], N=1, constant row,
[1000,1,2,3] overflow case, 1023/4096/500k random, 1e-5).

## Benchmarks (GB10, sm_121; N=500k, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch composed (exp out=, sum, div_) | 0.0286 ms | 210 GB/s |
| triton 4-kernel partials (kept) | 0.0286 ms | 210 GB/s |
| F.softmax (allocates) | 0.1094 ms | 55 GB/s |
| triton atomic-sum (first) | 0.1197 ms | 50 GB/s |
| CUDA 3-pass (phase-1) | — | 156 GB/s |

## Teaching pass

- Global reductions across blocks: prefer PARTIALS-then-reduce over
  atomics-on-one-address whenever the block count exceeds a few dozen —
  4× at just 489 blocks.
- Masked lanes are real lanes: `other` values flow into every
  subsequent op — pick identities that vanish (−inf for exp-softmax,
  0 for sums).
- The exp-sum kernel's store of one partial per block replaces both an
  atomic AND a second full read of x in the reduction pass.
