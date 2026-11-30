# 3D Subarray Sum — Triton transcript (LeetGPU #49)

**Spec**: sum over input[S_DEP..E_DEP][S_ROW..E_ROW][S_COL..E_COL],
int32 exact; layout `((d*m)+r)*k+c`; perf 500³ with
depth[11..498]/rows[0..499]/cols[0..499] (~1.2e8 terms).

## Kernel

`_rowsum3b_kernel`: one program per (depth, row) line — grid =
ndepth·nrows, decoded as `d_off = pid // nrows, r_off = pid % nrows`.
Per line, BLOCK_C=1024 lanes walk the column window with int64 address
math (`(d·m + r)·k + c` reaches 1.25e8); `tl.sum` into one int32
partial per line; the host folds the ≤250k line partials with
`part.long().sum()` and `fill_`s the scalar.

The 3-D shape changes nothing structurally over #48 — the line
decomposition just flattens two of the three axes into the grid.

## Result

```
== 3d-subarray-sum: triton PASS        (all 5 spec cases)
PASS 3d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-subarray-sum`.
