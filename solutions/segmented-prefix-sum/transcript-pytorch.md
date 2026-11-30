# Segmented Exclusive Prefix Sum — PyTorch transcript (LeetGPU #70)

**Spec**: out[i] = exclusive prefix within i's segment; tol 1e-3; perf
N=50M, segments of 256.

## Implementation

fp64 decomposition: `seg = cumsum(flags) - 1`; global exclusive cumsum
`gc = cumsum(v) - v`; segment starts `starts = gc[nonzero(flags)]`;
`out = gc - starts[seg]`, `copy_` to fp32. Verified element-identical
(1e-6) to the harness's serial reset loop on all cases before use.
All 6 spec cases pass.

## Result

```
== segmented-prefix-sum: pytorch PASS  (all 6 spec cases)
PASS segmented-prefix-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh segmented-prefix-sum`.
