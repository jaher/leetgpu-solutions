# 2D Subarray Sum — Triton transcript (LeetGPU #48)

**Spec**: sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact (perf
range sums < 2^31 by construction). Perf 10000×10000, rows[0..9998],
cols[1..9999]. The input arrives FLAT (n·m 1-D).

## Kernel

`_rowsum_kernel`: one program per window row (grid = nrows). Per row,
BLOCK_C=1024 lanes walk the column window in 1024-wide chunks
(`x[row·m + sc + cols]` with `row.to(tl.int64)` for the address math —
row·m reaches 1e8, past int32's comfortable range for generality),
`tl.sum` into one int32 partial per row; the host folds the ≤10000 row
partials with `part.long().sum()` and `fill_`s the scalar.

Note: the spec2 check reshapes the flat input with `x.view(n, m)`
before slicing — the harness convention passes 1-D buffers even for
2-D problems.

## Result

```
== 2d-subarray-sum: triton PASS        (all 5 spec cases)
PASS 2d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-subarray-sum`.
