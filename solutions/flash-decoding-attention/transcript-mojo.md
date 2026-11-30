# Flash Decoding Attention — Mojo (LeetGPU #141, hard)

Target: `python3 harness/test_phase2.py mojo flash-decoding-attention`
(= `mojo solutions/flash-decoding-attention/
flash_decoding_attention.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 5/5 self-check cases** (statement
example, T=1/S=1, D=256 max, T=16, moderate 4/512/8/128).

## Kernel layout

`fd_kernel2` — thread per (t, h, d): each thread folds the head max
and z by recomputing the score dots over all D (the #96/#112/#148
deterministic-redundancy pattern — no device scratch needed for the
D-wide accumulator), then accumulates its own output feature; final
divide.

## Notes

- Statement-example constants hardcoded; all device scalars
  Int32(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
flash-decoding-attention --skip-cuda` →
`PASS flash-decoding-attention (triton:PASS pytorch:PASS mojo:PASS)`.
