# 2D Max Pooling — Triton transcript (LeetGPU #42)

**Spec**: NCHW max_pool2d with kernel_size/stride/padding; out dims
`(H+2p−k)//s + 1`; OOB window positions skipped; max of floats = exact;
atol=rtol=1e-5. Perf N=4, C=64, H=W=256, k=3, s=2, p=1.

## Kernel

One program per (BLOCK_H=32, BLOCK_W=32) output tile, grid flattened
as (n·c, ceil(ho/32), ceil(wo/32)). Accumulator starts at −inf; the
runtime k×k window loop gathers `(hh, ww) = (orow·s−p+ki, ocol·s−p+kj)`
with per-axis bounds masks (other=−inf keeps OOB out of the max) and
`tl.maximum` folds. Exact — no arithmetic beyond comparisons.

## Bug hit (fixed in-session)

First version indexed with `hh = orow[:, None] * s - p + ki` — hh was
ALREADY 2-D (BH,1), so the load's second `hh[:, None]` made (BH,1,1)
and broadcast the window to (BH,BW,BW): "loop-carried variable acc has
initial type (32,32) fp32 but is re-assigned (32,32,32)". Fix: keep hh
1-D (`orow * s - p + ki`) and apply `[:, None]` exactly once in the
load address. Same double-indexing family as the #10 mask-shape bug —
the rule: apply `[:, None]`/`[None, :]` at the USE SITE, not the
definition site.

## Result

```
== 2d-max-pooling: triton PASS         (all 5 spec cases)
PASS 2d-max-pooling (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-max-pooling`.
