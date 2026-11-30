# 3D Subarray Sum — PyTorch transcript (LeetGPU #49)

**Spec**: sum over the 3-D window, int32 exact; layout
`((d*m)+r)*k+c`; perf 500³.

## Implementation

`inp.view(n, m, k)` (depth-major layout matches the harness ref's
index arithmetic exactly), slice the 3-D window, `.long().sum()`,
`out.fill_`. All 5 spec cases pass including the 125M-element perf
window.

## Result

```
== 3d-subarray-sum: pytorch PASS       (all 5 spec cases)
PASS 3d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-subarray-sum`.
