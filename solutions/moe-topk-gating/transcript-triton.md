# MoE Top-K Gating — Triton transcript (LeetGPU #67)

**Spec**: per row of (M,E) logits: top-k DESCENDING with STABLE ties
(lower index first), softmax over the k values; outputs weights (M,k)
tol 1e-4 and indices (M,k) int32 exact. Perf M=1024, E=64, k=2.

## Structure

The top-k #29 k-rounds scheme applied per row (rows independent, grid
(m, nb)):

1. `_row_maxval_kernel` — per (row, block) max over unmasked columns
   into part_v.
2. Row max via `torch.max(part_v, dim=1)` (values into row_val).
3. `_row_firstidx_kernel` — per (row, block) the first absolute column
   attaining the row max (`tl.min(where(v == s, offs, e))`), part_i.
4. Host fold: `best.min(dim=1).values` — the lowest absolute column
   among the per-block first-hits; mask that one column
   (`col_mask.scatter_`), record the logit.
5. After k rounds: `torch.softmax` over the k selected logits.

## Bugs hit (fixed in-session)

1. `torch.max(..., out=)` needs BOTH tensors (values AND indices) — a
   `None` second element is a TypeError; allocated an idx_scratch.
2. `best.argmin(dim=1)` returns the BLOCK POSITION, not the candidate
   value — the candidates hold absolute column ids, so the selection
   must be `best.min(dim=1).values` (case 0: want column 1, got block
   0). Same value-vs-position family as the row-argmax lesson.

Tie stability: torch.topk was rejected up front (CUDA tie order is
higher-index-first — verified with [1,3,3,2]); the k-rounds
first-index rule gives stable ties by construction, matching the
harness's stable_sort.

## Result

```
== moe-topk-gating: triton PASS        (all 6 spec cases)
PASS moe-topk-gating (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh moe-topk-gating`.
