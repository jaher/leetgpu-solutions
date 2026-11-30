# MoE Top-K Gating — PyTorch transcript (LeetGPU #67)

**Spec**: per-row top-k desc + STABLE ties + softmax over the k values;
weights tol 1e-4, indices exact; perf M=1024, E=64, k=2.

## Implementation

`torch.sort(logits, dim=1, descending=True, stable=True)` — stable
descending gives exactly the harness's stable_sort semantics (ties →
lower original index). torch.topk was explicitly rejected: on CUDA it
returns ties higher-index-first (verified: [1,3,3,2] → indices [2,1],
harness wants [1,2]). Then `softmax(vals[:, :k])` and `copy_` for both
outputs. All 6 spec cases pass.

## Result

```
== moe-topk-gating: pytorch PASS       (all 6 spec cases)
PASS moe-topk-gating (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh moe-topk-gating`.
