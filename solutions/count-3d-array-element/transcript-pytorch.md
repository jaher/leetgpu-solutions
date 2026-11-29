# Count 3D Array Element — PyTorch transcript (LeetGPU #45)

**Spec**: count of input == P over N×M×K int32; exact; perf 125M.

## Implementation

`(inp == p).sum()` — exact integer reduction; `out.fill_(count)`.
All 4 spec cases pass including the 500³ perf shape.

## Result

```
== count-3d-array-element: pytorch PASS (all 4 spec cases)
PASS count-3d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-3d-array-element`.
