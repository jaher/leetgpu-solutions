# Multi-Head Latent Attention Decode — Mojo (LeetGPU #114, hard)

Target: `python3 harness/test_phase2.py mojo
multi-head-latent-attention`
(= `mojo solutions/multi-head-latent-attention/
multi_head_latent_attention.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 5/5 self-check cases** (statement
example, 1/1/4/8/2, 4/16/1/8/1, 8/32/16/1/4, 16/128/64/128/64).

## Kernel layout

Four kernels, all thread-per-output-element fp64:

- `qtil_kernel` — thread per (h, r): fold over d.
- `score_kernel` — thread per (h, t): full-rank + rope dot; scores
  stored to a (H, S) buffer (deterministic, no max-reduction races at
  all — the m fold happens in the consumer).
- `latent_kernel` — thread per (h, r): folds m and z from the score
  buffer, then latent[r] = Σ w_t·c_t[r]. z recomputed per thread
  (identical value, deterministic — the #96/#112 redundancy pattern).
- `proj_kernel` — thread per (h, d): fold over rank (the big GEMM).

The score-buffer design avoids the max-reduction soft spot from #96
entirely: every thread that needs m folds it from the same buffer.

## Mojo 1.2 conventions applied

- Float64 kernel params need Float64(...) at the enqueue call site —
  passing Float32(scale) into a Float64 slot fails the DevicePassable
  constraint check (`argument #8 ... is not encodable as the declared
  function argument type 'SIMD[float64, 1]'`).
- All device scalars Int32(...); exp from std.math is fp64-capable.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
multi-head-latent-attention --skip-cuda` →
`PASS multi-head-latent-attention (triton:PASS pytorch:PASS
mojo:PASS)`.
