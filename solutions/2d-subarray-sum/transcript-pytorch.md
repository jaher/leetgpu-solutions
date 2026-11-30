# 2D Subarray Sum — PyTorch transcript (LeetGPU #48)

**Spec**: sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact; perf
10000×10000.

## Implementation

`inp.view(n, m)` then slice the window and `.long().sum()`;
`out.fill_(result)`. All 5 spec cases pass including the 100M perf
shape.

## Result

```
== 2d-subarray-sum: pytorch PASS       (all 5 spec cases)
PASS 2d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-subarray-sum`.
