# Fused Linear Cross Entropy — Mojo (LeetGPU #129, hard)

Target: `python3 harness/test_phase2.py mojo fused-linear-cross-entropy`
(= `mojo solutions/fused-linear-cross-entropy/
fused_linear_cross_entropy.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 6/6 self-check cases** (statement
example, N=1, V=2, large logits ±300, zero-X log(V), moderate
32/64/512).

## Kernel layout

- `row_kernel` — thread per row: two passes over V (max + target
  pick, then Σ e^{z−max}), fp64 dots fused into the stream.
- `mean_kernel` — single thread: mean of parts → fp32 loss[0].

## Mojo 1.2 conventions applied

- `UInt64(v_n)` cast for the RNG mod; Int32 target widen via Int().
- exp/log from std.math fp64-capable.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-linear-cross-entropy --skip-cuda` →
`PASS fused-linear-cross-entropy (triton:PASS pytorch:PASS
mojo:PASS)`.
