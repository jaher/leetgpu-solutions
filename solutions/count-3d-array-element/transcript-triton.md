# Count 3D Array Element — Triton transcript (LeetGPU #45)

**Spec**: count of input == P over N×M×K int32; exact; perf 500³ =
125M, values [1,3), P=2.

## Kernel

Identical scheme to #44 (flat indexing makes the 3-D shape irrelevant
to the reduction): per-block `(x == P)` masked sums into an int32
partials vector (nb ≈ 122071 at the perf shape), host fold, `fill_`.

## Result

```
== count-3d-array-element: triton PASS (all 4 spec cases)
PASS count-3d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-3d-array-element`.
