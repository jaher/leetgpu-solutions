# Attention with Linear Biases — PyTorch transcript (LeetGPU #55)

**Spec**: attn = softmax_dim1(Q·K^T/sqrt(d) + alpha·(m−n))·V; tol
1e-3.

## Implementation

`s = q @ k.T / sqrt(d)` (fp32 matmul, default 'highest' precision —
no TF32), the ALiBi bias as a broadcast `alpha·(arange(m)[:,None] −
arange(n)[None,:])`, `softmax(dim=1)`, `@ v`, `copy_`. The fp64
reference in the spec2 is TF32-free by construction and the manual
cross-check agreed to 1e-9 (torch-verify-first). All 5 spec cases
pass.

## Result

```
== attn-w-linear-bias: pytorch PASS    (all 5 spec cases)
PASS attn-w-linear-bias (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh attn-w-linear-bias`.
