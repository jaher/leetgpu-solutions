# Max Subarray Sum — PyTorch transcript (LeetGPU #51)

**Spec**: max sum of any contiguous window of EXACTLY W elements,
int32; exact compare; perf N=50000, W=25000.

## Implementation

All-int64 prefix route: `cs = torch.cumsum(x.long(), 0)`; window sums
via clone/slice (`sums = cs[W-1:]; sums[1:] -= cs[:n-W]`); global max;
`out.fill_`. Exact (verified element-identical to the harness's manual
sliding window on all 7 cases before use — torch-verify-first).

## Result

```
== max-subarray-sum: pytorch PASS      (all 7 spec cases)
PASS max-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh max-subarray-sum`.
