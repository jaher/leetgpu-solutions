# Nearest Neighbor — Triton transcript (LeetGPU #38)

**Spec**: indices[i] = argmin_{j≠i} |p_i − p_j|², N 3D points (flat
N·3), EXACT integer output, ties → lowest j. Perf N=10000, coords
[−1000,1000).

## Kernel

One program per query i (grid = N). The j-scan runs in BLOCK_J=1024
chunks: per chunk, a masked (j < n, j ≠ i → else +inf) squared-distance
vector, then `tl.min` for the chunk min and a second
`tl.min(where(d == cmin, j, 1<<30))` for the LOWEST index among the
chunk's ties; the chunk winner folds into the running best with strict
`<` (first chunk wins cross-chunk ties → lowest j overall).

## Note

The chunk-tie rule matters: `tl.min(d, return_indices=True)` would
also give the first index, but the explicit two-step min keeps the
cross-chunk fold obviously correct. All 6 spec cases pass (N=2 → the
only candidate each way; N=10000 perf shape).

## Result

```
== nearest-neighbor: triton PASS       (all 6 spec cases)
PASS nearest-neighbor (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh nearest-neighbor`.
