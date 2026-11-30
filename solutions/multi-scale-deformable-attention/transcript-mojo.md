# Multi-Scale Deformable Attention — Mojo (LeetGPU #123, hard)

Target: `python3 harness/test_phase2.py mojo
multi-scale-deformable-attention`
(= `mojo solutions/multi-scale-deformable-attention/
multi_scale_deformable_attention.mojo`, self-checked against an fp64
host reference). Result: **PASS, 4/4 self-check cases** (statement
example, random in-range, out-of-range [−0.25, 1.25], moderate
16/4/8).

## Kernel layout

`msda_kernel` — thread per (q, h, d): loops (l, p) and the 4 corners
in fp64; level geometry from device-side (shapes, starts) tables
(host-computed prefix sum); the corner validity test is a plain
branch (rr/cc in-grid) — zero contribution outside.

## Mojo 1.2 conventions applied

- `floor` needs an explicit std.math import (the #149 lesson).
- Statement-example constants hardcoded (comptime lists don't
  iterate).
- All device scalars Int32(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
multi-scale-deformable-attention --skip-cuda` →
`PASS multi-scale-deformable-attention (triton:PASS pytorch:PASS
mojo:PASS)`.
