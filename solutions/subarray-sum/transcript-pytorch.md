# Subarray Sum — PyTorch transcript (LeetGPU #47)

**Spec**: output[0] = sum input[S..E] inclusive, int32 exact; perf
N=100M.

## Implementation

`inp[s:e+1].long().sum()` (the .long() cast is free headroom and exact
regardless of value range); `out.fill_(result)`. All 6 spec cases pass
including the 100M perf shape.

## Result

```
== subarray-sum: pytorch PASS          (all 6 spec cases)
PASS subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh subarray-sum`.
