# Multi-LoRA Batched Linear — Mojo (LeetGPU #133, medium)

Target: `python3 harness/test_phase2.py mojo multi-lora-batched-linear`
(= `mojo solutions/multi-lora-batched-linear/
multi_lora_batched_linear.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 4/4 self-check cases** (statement
example, mixed random, all-−1, moderate 64/64/64/4/4).

## Kernel layout

- `base_kernel` — thread per (t, n): fp64 dot over K.
- `lora_kernel` — thread per (t, n): if adapter ≥ 0, fold r then k
  (`xA[r] = Σ_k x·A[a,k,r]`, then `acc += B[a,r,n]·xA[r]`) and
  read-modify-write y with `+= scale·acc`. The r/k fold order gives
  each thread the full (K→R→N) chain without scratch.

## Notes

- Statement-example constants hardcoded (comptime list iteration
  doesn't work — the #20 lesson).
- `Int32((rng_state >> 33) % UInt64(l_n + 1)) - 1` generates ids in
  [−1, L−1].
- Float64 kernel arg (scale) passed as Float64(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
multi-lora-batched-linear --skip-cuda` →
`PASS multi-lora-batched-linear (triton:PASS pytorch:PASS mojo:PASS)`.
