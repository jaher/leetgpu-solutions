# Softcapped Sliding Window Attention — Triton (LeetGPU #152, hard)

Target: `python3 harness/test_phase2.py triton softcapped-sliding-window-attention`
Result: **PASS, all 11 cases, first try** (fp64 torch-verified spec,
`harness/specs2/softcapped-sliding-window-attention.py`, tol 1e-5).

## Design

`_swa_kernel[(seq_len, num_q_heads)]` — thread per (query i, head h):
window j in [max(0, i−w+1), i]; two fp64 passes (max of the softcapped
scores — they're bounded by cap so the start value hardly matters —
then z + the D-wide V-accumulator); every score squashed with
`cap * (2/(1+exp(−2·sc/cap)) − 1)` — the exp-form tanh (tl.math.tanh
is missing in Triton 3.8.0), with the 1/√d scale applied BEFORE the
cap; GQA head g = h // (Hq/Hkv); final divide.

## Notes

- The cap sits between scale and softmax: sc·scale/cap → tanh → ·cap.
  Getting the two divisions in the wrong order saturates silently
  (tanh(±large) = ±1, all scores ±cap, softmax still well-defined but
  wrong); the w=3/cap=30 and small-cap cases pin it.
- Window bounds are per-thread scalars — `lo = max(i−W+1, 0)` before
  the loops keeps every load in-bounds; no masks beyond the D tail.
- Statement example hand-checked (row 0 = V[0] = [1, 2] since the
  window of i=0 is just key 0; row 1 mixes keys 0/1 with weights
  [1, e^0.8875]).
