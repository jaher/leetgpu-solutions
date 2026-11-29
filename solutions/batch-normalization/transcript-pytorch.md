# Batch Normalization — PyTorch transcript (LeetGPU #40)

**Spec**: per-channel batchnorm, biased var, eps inside sqrt; tol
1e-4; perf N=5000, C=512.

## Implementation

fp64 stats (`mean`, biased `var`, `invstd = 1/sqrt(var+eps)`), then
the elementwise affine composed from out=-capable ops:
`torch.sub(inp, mean, out=out)` → `out.mul_(gamma)` →
`out.mul_(invstd)` → `out.add_(beta)`.

## Bug hit (fixed in-session)

First version wrote `out.div_(invstd)` — dividing by
`invstd = 1/sqrt(var+eps)` **multiplies** by `sqrt(var+eps)` (values
~7×–20× too large; max diff ~114). The normalize step multiplies by
1/sqrt(var+eps); the fix is `mul_(invstd)`. Symptom pattern: correct
sub/mul stages, uniformly-scaled-wrong values after the divide stage.

## Result

```
== batch-normalization: pytorch PASS   (all 4 spec cases)
PASS batch-normalization (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh batch-normalization`.
