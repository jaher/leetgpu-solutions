# Count 2D Array Element — PyTorch transcript (LeetGPU #44)

**Spec**: count of input[i] == K; exact; perf 100M elements.

## Implementation

`(inp == k).sum()` — boolean-mask integer reduction, exact; result
written with `out.fill_(count)`. All 5 spec cases pass including the
10000×10000 perf shape.

## Result

```
== count-2d-array-element: pytorch PASS (all 5 spec cases)
PASS count-2d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-2d-array-element`.
