# Count 2D Array Element — Triton transcript (LeetGPU #44)

**Spec**: count of input[i] == K over N×M int32; exact integer output.
Perf 10000×10000 (100M), values [1,3), K=1.

## Kernel

`_partial_kernel`: BLOCK=1024 lanes per program, masked load,
`(x == K).to(int32)` summed with `tl.sum` into one int32 partial per
block (nb ≈ 97657 at the perf shape). The partial fold runs on the
host (`part.sum()`) — nb far exceeds one block's capacity (the #35
lesson), and int64 host accumulation is exact. `out.fill_(count)`
writes the scalar.

## Result

```
== count-2d-array-element: triton PASS (all 5 spec cases)
PASS count-2d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-2d-array-element`.
