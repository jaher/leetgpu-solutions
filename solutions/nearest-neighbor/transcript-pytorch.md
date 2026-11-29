# Nearest Neighbor — PyTorch transcript (LeetGPU #38)

**Spec**: indices[i] = argmin_{j≠i} |p_i − p_j|²; exact; ties → lowest
j; perf N=10000.

## Implementation

`torch.cdist(pts, pts) ** 2` for the full N×N squared-distance matrix
(fp32, same arithmetic class as the harness loop — verified
element-wise identical to a manual double loop at N=1000 including
fp32 rounding), diagonal set to +inf, `argmin(dim=1)` (torch.argmin
returns the FIRST minimal index = lowest j on ties), copy_ as int32.

The cdist-based reference in the spec2 was validated against the
manual scan before use (torch-verify-first). All 6 spec cases pass.

## Result

```
== nearest-neighbor: pytorch PASS      (all 6 spec cases)
PASS nearest-neighbor (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh nearest-neighbor`.
