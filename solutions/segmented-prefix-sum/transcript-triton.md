# Segmented Exclusive Prefix Sum — Triton transcript (LeetGPU #70)

**Spec**: out[i] = exclusive prefix sum within i's segment (flags[i]=1
starts a segment); tol 1e-3. Perf N=50M, segments of 256.

## Structure

Decomposition route (exact, fp64):

1. Global exclusive scan via the #16 two-level Triton kernels
   (`_scan_kernel` per-block `tl.cumsum` + block totals, small scan of
   the partials, `_add_offsets_kernel` per-block offset add), then
   `g = inclusive - values`.
2. Segment starts: `start_pos = nonzero(flags)`; `starts = g[start_pos]`
   (a tiny gather — nseg << n).
3. `seg = cumsum(flags) - 1`; `out = g - starts[seg]`; `copy_` to fp32.

The spec2 reference was validated against the harness's serial
reset-loop before use (the first draft's flip-scatter "first occurrence"
trick was replaced by the flag-position gather after the scatter's
duplicate-index write order proved unreliable on CUDA).

## Result

```
== segmented-prefix-sum: triton PASS   (all 6 spec cases)
PASS segmented-prefix-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh segmented-prefix-sum`.
