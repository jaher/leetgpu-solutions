# 2D Max Pooling — PyTorch transcript (LeetGPU #42)

**Spec**: NCHW max_pool2d, kernel/stride/padding; exact; perf
4×64×256×256 k=3 s=2 p=1.

## Implementation

`F.max_pool2d(inp, kernel_size, stride, padding)` — the −inf padding
matches the harness's skip-OOB semantics (verified element-identical
against a manual quadruple loop on the odd-dims padded case before
use); `copy_` into the out buffer. All 5 spec cases pass.

## Result

```
== 2d-max-pooling: pytorch PASS        (all 5 spec cases)
PASS 2d-max-pooling (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-max-pooling`.
