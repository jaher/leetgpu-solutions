# Integral Image — PyTorch transcript (LeetGPU #77)

**Spec**: summed area table; row-then-column scan reference; size-
scaled tolerance; perf 8192×8192.

## Implementation

`torch.cumsum(x, dim=1)` then `torch.cumsum(res, dim=0)` — exactly the
reference's row-then-column order in fp32; `copy_` into the out
buffer. All 7 spec cases pass.

## Result

```
== integral-image: pytorch PASS        (all 7 spec cases)
PASS integral-image (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh integral-image`.
