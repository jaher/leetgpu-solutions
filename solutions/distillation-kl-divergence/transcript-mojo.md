# Distillation KL Divergence — Mojo (LeetGPU #150, medium)

Target: `python3 harness/test_phase2.py mojo
distillation-kl-divergence`
(= `mojo solutions/distillation-kl-divergence/
distillation_kl_divergence.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 7/7 self-check cases** (both statement
examples, N=1/V=1, random T=2/10, extremes ±500, identical T=0.5).

## Kernel layout

`kl_kernel` — one thread per row (grid N, block 1): four serial
passes over V in fp64 — row maxes, shifted exp sums, LSEs, and the
kl fold `Σ p(a−b) + LSE_b − LSE_a`. V ≤ 512 in the self-check
shapes; the CUDA reference parallelizes the reduction for the perf
shape (V = 128256, noted).

## Mojo 1.2 conventions applied

- exp/log from std.math are fp64-capable (unlike cos/sin — the #93
  lesson).
- Float64 kernel arg (T) passed as Float64(...) at the enqueue
  (the #114 DevicePassable lesson).
- V=1 edge: the max passes seed at −1e30; a single −0.0/T row still
  gives za = exp(0) = 1, LSE = 0.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
distillation-kl-divergence --skip-cuda` →
`PASS distillation-kl-divergence (triton:PASS pytorch:PASS
mojo:PASS)`.
