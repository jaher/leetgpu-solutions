# Split-KV Attention Reduction — Mojo (LeetGPU #128, medium)

Target: `python3 harness/test_phase2.py mojo
split-kv-attention-reduction`
(= `mojo solutions/split-kv-attention-reduction/
split_kv_attention_reduction.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 5/5 self-check cases** (statement
example, S=1, random, extreme ±100 spread, moderate 16/8/32).

## Kernel layout

- `max_kernel` — thread per (h, s-chunk of 4): private fp64 max over
  its striped range into a DISJOINT slot `mb[h, chunk]` (the #96
  benign-duplicate lesson applied properly — no shared-slot races).
- `merge_kernel` — thread per (h, d): folds the 4 slots into the true
  head max, then w/z/acc over S, final divide.

## Notes

- The -inf-split case uses the -3.4e38 Float32 stand-in (exp of the
  shifted value underflows to 0 — same drop-out behavior).
- All device scalars Int32(...); exp fp64-capable.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
split-kv-attention-reduction --skip-cuda` →
`PASS split-kv-attention-reduction (triton:PASS pytorch:PASS
mojo:PASS)`.
