# Paged Chunked Prefill Attention — PyTorch (LeetGPU #145, hard)

Target: `python3 harness/test_phase2.py pytorch paged-chunked-prefill-attention`
Result: **PASS, all 10 cases** (fp64 torch-verified spec).

## Design

Per sequence: build the token→cache-row map once
(`tokrows = (blk·bs + slot)·Hkv` for t = 0..L−1 via the block table),
then per query token/head gather the causal prefix rows
(`Kf[tokrows[:p+1] + g]`), softmax the fp64 scores, weighted V sum.
Slow at the mixed case (~50 s in the pure-Python per-(i,h) loop) but
correct; the harness measures correctness.

## Debugging story

- **Element-vs-row offsets (again).** First draft multiplied the
  block-row base by `num_kv_heads * head_dim` and indexed `Kf[base]`
  with it — but Kf is viewed (-1, d), so the index is a ROW number:
  the correct row is (blk·bs + slot)·Hkv + g. The wrong version
  tripped a gather OOB assert on the statement case (row 8 of a
  6-row pool).
- Spec bugs found while validating: `_case` built the output with
  ns/total_q/d indices off by the tuple layout AND appended `out`
  at the end instead of the signature position 6 (solve's 7th
  parameter). Both fixed in the spec; the statement case (hand-built
  tuple) was already consistent, which is what let case 0 catch the
  real offset bug first.
- CUBLAS_STATUS_ALLOC_FAILED on the first run was a stale-context
  artifact of the earlier OOB assert poisoning the CUDA context —
  rerun clean after the fix.

## Notes

- Statement example verified by the reference:
  [[1.5, 1.5], [1.5, 1.5]] / [[2, 2], [1.6626, 1.6626]].
- tokrows built with long() indices; gather of the full-L rows once
  per sequence, prefix slices per token — O(L) gathers per (s, h),
  fine at spec shapes.
