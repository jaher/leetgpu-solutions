# dot-product — Modular Mojo transcript

## Goal

LeetGPU #17 (medium), phase 2, Mojo path: `result[0] = A·B` on the GB10
via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two-kernel partials scheme (the reduction round's template): per-block
mul+sum into per-lane slots, one-block column reduce, host folds 256
values. Fully routine — first try passed.

## Verification

`python3 harness/test_phase2.py mojo dot-product` → PASS (2 cases:
[1,2,3,4]·[5,6,7,8] = 70.0 exact, and a 1,000,003-element random pair
vs host fp64 dot at 2.7e-7 relative).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the structure's pace is the Triton
number above (0.137 ms at 4M, L2-boosted).

## Teaching pass

- The two-kernel partials template now solves any block-reducible
  reduction in Mojo without atomics: mul-sum, exp-sum (softmax), max.
- Mixed-sign dot products keep the relative-error check honest only
  with the +1.0 floor in the denominator (dot can be near zero) — the
  allclose-style floor transfers from geglu.
