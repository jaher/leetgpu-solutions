# min-p-sampling — Triton transcript

## Goal

LeetGPU #104 (medium), phase 2, Triton path: row-wise min-p filtering —
shift by row max, exp, keep exp ≥ min_p (zero the rest), renormalize
over survivors. atol=rtol=1e-5. Perf B=64, V=128000.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Four kernels over a 2D grid (row, V-chunk): rowmax (chunked atomic_max
into per-row scalars — B addresses, low contention), maskexp (exp(x−m)
with the min_p threshold folded into the where), rowsum (one program
per row, chunk-loop accumulation — no atomics), norm (grid-wide divide
by the per-row sum).

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton min-p-sampling` → PASS (6 cases:
[1,2,3] mp=0.05, tied maxima [3,3,1,−2] mp=0.5, min_p=0 (plain softmax,
constant row), 4×16, 8×1023, and the 64×128000 perf shape, 1e-5).

## Benchmarks (GB10, sm_121; B=64, V=128000, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton 4-kernel | 0.906 ms | 108 GB/s |
| pytorch in-place chain | 1.540 ms | 64 GB/s |
| CUDA rowwise (phase-1) | — | ~110 GB/s |

108 GB/s across the 3-pass working set (read logits, write masked exps,
read+write for the norm — the rowsum pass is a third read).

## Teaching pass

- min-p is softmax with a threshold folded into the exp pass — one
  extra `tl.where`, no extra pass.
- Per-row scalars (max, sum) via B atomic addresses scale fine (64
  rows); the rowsum chunk-loop avoids any sum atomics.
- The in-place torch chain (exp out= → masked_fill_ → div_) is 1.7×
  off — masked_fill_ is a separate kernel.
