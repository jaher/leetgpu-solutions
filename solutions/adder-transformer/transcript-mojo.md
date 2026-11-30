# Adder Transformer Inference — Mojo transcript (LeetGPU #76)

**Spec**: batched autoregressive decode; tolerance 2e-3; perf
batch=100000.

## Kernel

`decode_kernel`: one thread per batch element (grid ceil(B/256) × 256);
the scalar fp64 decode loop over 42 positions mirrors the reference
exactly (embedding → UnitRMS → Q/K/V → RoPE → two-pass attention over
the global-scratch KV cache → gated carry; decode steps argmax the 10
logits first). fp64 everywhere.

Self-check: B=1/100/10000 against a full fp64 host decode — exact
within 2e-3 (bad 0 everywhere).

## Mojo 1.2 findings (fixed in-session)

- **fp64 cos/sin are NOT supported in GPU kernels** ("DType.float64 is
  not supported for cos on NVIDIA GPU") — fp64 exp and sqrt ARE. Fix:
  fp32 cos/sin widened to fp64 (rotation error ~1e-6, irrelevant at
  2e-3).
- The comptime S2/scale constants (which contain cos(0.3·om)) also
  failed instantiation inside the kernel — hardcoded the numeric value
  `scale = 52.91764988494997` (computed host-side in python with the
  exact reference formula).
- Dead placeholder code removed; the inline `if {} else {}` expression
  in the tolerance computation replaced with statement form.

## Result

```
case B=1 ok (bad 0)
case B=100 ok (bad 0)
case B=10000 ok (bad 0)
== adder-transformer: mojo PASS
PASS adder-transformer (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh adder-transformer`.
