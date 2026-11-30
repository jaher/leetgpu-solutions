# INT8 KV-Cache Attention — Mojo (LeetGPU #96, medium)

Target: `python3 harness/test_phase2.py mojo int8-kv-cache-attention`
(= `mojo solutions/int8-kv-cache-attention/int8_kv_cache_attention.mojo`,
self-checked against an fp64 host reference over the same inputs).
Result: **PASS, 5/5 self-check cases** (1x3x4 statement, 1x1x8,
2x16x16 full-range, 4x64x32, 2x32x256).

## Kernel layout

- `scores_kernel` — block per head (grid H, 256 threads): threads tile
  s, fp64 dequant dot per s, each thread writes its PRIVATE fp64 max
  to its own slot `mb[h, tid]` (256 slots per head, no cross-thread
  races — the same benign-duplicate discipline as the `changed` flag
  but with disjoint slots so the fold is deterministic).
- `final_kernel2` — block per (head, d-chunk of 32), thread per
  column: each thread folds the 256 max slots into the true head max
  (deterministic), then redundantly recomputes the full-D fp64 score
  dot and z (identical across threads, no shared state), folds
  `w = exp(score − m)` into its own column's accumulator, final
  divide. Full-D dot in every chunk (the Triton chunked-q lesson
  applied up front).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
int8-kv-cache-attention --skip-cuda` →
`PASS int8-kv-cache-attention (triton:PASS pytorch:PASS mojo:PASS)`.
