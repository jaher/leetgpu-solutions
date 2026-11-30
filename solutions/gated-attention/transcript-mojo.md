# Gated Attention — Mojo (LeetGPU #147, hard)

Target: `python3 harness/test_phase2.py mojo gated-attention`
(= `mojo solutions/gated-attention/gated_attention.mojo`, self-checked
against an fp64 host reference). Result: **PASS, 5/5 self-check
cases** (statement example, M=1, dk=1, h=1, moderate 64/128/8).

## Kernel layout

- `gate_kernel` — thread per (m, n): fp64 dot with the (in, out) W_g
  layout `W[k*DM + n]` (the transpose lesson applied up front), sigmoid.
- `attn_kernel` — thread per (head, q-row): 3-pass causal softmax
  over keys 0..i (the #53 template), 64-bit... Int loop bounds.
- `mul_kernel` — elementwise head ⊙ gate.

## Notes

- Statement-example constants hardcoded for kind 0 (the comptime-list
  lesson).
- All device scalars Int32(...) at the enqueue.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
gated-attention --skip-cuda` →
`PASS gated-attention (triton:PASS pytorch:PASS mojo:PASS)`.
