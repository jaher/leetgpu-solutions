# Matrix Power — PyTorch transcript (LeetGPU #37)

**Spec**: output = input^P; tol 1e-3; perf N=512, P=3.

## Implementation

Binary exponentiation with `@` (cuBLAS fp32 GEMM): result starts at
the identity, base = A.clone(); square/multiply per the bits of P;
`out.copy_(result)`. All 6 spec cases pass at 1e-3.

## Result

```
== matrix-power: pytorch PASS          (all 6 spec cases)
PASS matrix-power (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh matrix-power`.
