# Monte Carlo Integration — PyTorch transcript (LeetGPU #35)

**Spec**: result = (b−a)·mean(y); tol 0.01+0.01·|ref|; perf N=10M,
y ∈ [−1000,1000).

## Implementation

`y_samples.sum()` (torch's tree-order fp32 reduction — the CUDA-core
reduction path, no TF32 involvement for pure adds) then
`result.fill_((b−a)·s/N)` for the scalar output. Measured error at the
perf shape vs the fp64 reference: ~1e-3, an order inside the
0.01+0.01·|ref| tolerance.

All 4 spec cases pass (N=1, 4, 1000, 10M).

## Result

```
== monte-carlo-integration: pytorch PASS (all 4 spec cases)
PASS monte-carlo-integration (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh monte-carlo-integration`.
