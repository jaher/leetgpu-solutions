# dot-product — Triton transcript

## Goal

LeetGPU #17 (medium), phase 2, Triton path: `result[0] = A·B` fp32 on
the GB10 (sm_121), N up to 4M. atol=rtol=1e-5. `solve(a, b, result, n)`
fills `result`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Two kernels (the softmax round's partials scheme): per-block mul+sum
partials into a (nb,) buffer, then one block reduces all partials into
the result. The reduce block must cover ALL partials — next power of
two ≥ nb (4096 partials at n=4M needs RB=4096, not 1024).

## Development

One bug found by the 4M case: the first draft's reduce block used
BLOCK=1024 with `mask = offs < nb` — nb=4096 meant only the first 1024
partials were summed (relative error 0.57 on the perf case). Fixed by
sizing the reduce block to the next pow2 ≥ nb. This is the same bug
class as the softmax phantom-lane issue: a mask/block-size mismatch on
the SECOND-level reduction.

## Verification

`python3 harness/test_phase2.py triton dot-product` → PASS (8 cases:
fixed patterns incl. ±1e6·1e-6, 1023/4096/4M random, 1e-5 vs torch.dot).

## Benchmarks (GB10, sm_121; N=4M, 50-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton partials | 0.1365 ms | 246 GB/s* |
| pytorch torch.dot | 0.1469 ms | 228 GB/s |
| CUDA two-per-thread tree (phase-1, 32M) | — | 249 GB/s |

*L2-boosted at this size (both inputs fit the 24 MB L2 together only at
4M... 32 MB total — partially resident; the number is honest for the
bench loop).

## Teaching pass

- Second-level reductions need their block size sized to the PARTIAL
  COUNT, not copied from the first level — the 4M case exists precisely
  to catch this (at n≤1023 one block covers everything and the bug is
  invisible).
- torch.dot (cuBLAS dot) is within 8% of the custom kernel — same
  streaming pattern.
