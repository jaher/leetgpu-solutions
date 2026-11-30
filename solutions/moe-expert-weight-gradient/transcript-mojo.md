# MoE Expert Weight Gradient — Mojo (LeetGPU #155, medium)

Target: `python3 harness/test_phase2.py mojo
moe-expert-weight-gradient`
(= `mojo solutions/moe-expert-weight-gradient/
moe_expert_weight_gradient.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 5/5 self-check cases** (statement
example, G=1 full, all-empty-but-one, mixed single-row/empty,
moderate skewed 8/256/32/32).

## Kernel layout

`dw_kernel` — thread per (g, k, n), flat over G·K·N: folds the
group's rows in fp64; empty groups skip (their pre-zeroed entries
remain 0 — the device dW buffer is copied from a zeroed host buffer
first, the UNINITIALIZED-device-buffer lesson).

## Mojo 1.2 conventions applied

- `UInt64(m_n // g_n)` cast for the RNG mod; `Int32(m_n)` for the
  offsets store (Int→Int32 conversions at 2 sites, the recurring
  lesson).
- Statement-example constants hardcoded.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
moe-expert-weight-gradient --skip-cuda` →
`PASS moe-expert-weight-gradient (triton:PASS pytorch:PASS
mojo:PASS)`.
