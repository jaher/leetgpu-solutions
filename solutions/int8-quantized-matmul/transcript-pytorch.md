# INT8 Quantized MatMul — PyTorch transcript (LeetGPU #32)

**Spec**: C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC); int32-exact
product sum; round-half-to-even.

## Implementation

torch has **no integer matmul on CUDA** (`addmm_cuda not implemented`
for Int AND Short), so the int32-exact accumulation goes through
float64: the shifted operands (a-zA) span [-255,255] and the product
sums satisfy |S| ≤ 255·255·K ≈ 1.3e8 for K=2048 — far below 2^53, so
fp64 is bit-exact for the integer part. Then the mandated fp32 path
(`corr.float() * (sA·sB/sC)`), `torch.round` (round-half-to-even, the
required rint), +zC, clamp, `copy_` into the int8 out buffer.

All 6 spec cases pass, including the crafted 5/2 → 2 half-to-even
case and the ±1-boundary allowance semantics of the CUDA harness.

## Result

```
== int8-quantized-matmul: pytorch PASS  (all 6 spec cases)
PASS int8-quantized-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh int8-quantized-matmul`.
