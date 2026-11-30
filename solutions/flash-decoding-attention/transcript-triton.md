# Flash Decoding Attention — Triton (LeetGPU #141, hard)

Target: `python3 harness/test_phase2.py triton flash-decoding-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec,
`harness/specs2/flash-decoding-attention.py`).

## Design

`_fd_kernel[(T, H)]` — thread per (query, head): two passes over the
full cache S (row max of the scaled scores, then z + the D-wide
V-accumulator), fp64, final divide. Head column slices of the
(S, H, D) layout; scale 1/√D.

## Notes

- The split-KV machinery from the CUDA reference (chunk partials +
  merge) is unnecessary for the harness shapes; the two-pass full-S
  form computes the identical result (the online-softmax merge is
  algebraically the same as the two-pass max/z form).
- Softmax dim is S = dim 2 of (T, H, S) — the spec's first draft used
  dim=1 (the H axis, size 1) which made all weights uniform [9, 12];
  the statement's [3, 4] / [3.4067, 4.4067] caught it.
- Statement example verified exactly.
