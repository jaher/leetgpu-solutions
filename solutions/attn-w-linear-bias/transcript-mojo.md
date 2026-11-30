# Attention with Linear Biases — Mojo transcript (LeetGPU #55)

**Spec**: attn = softmax_dim1(Q·K^T/sqrt(d) + alpha·(m−n))·V; tol
1e-3.

## Kernels

Two-pass per query row (the softmax-attention #6 template, no
smem/atomics):

1. `rowmax_kernel` — one block per query row; 256 lanes stride the N
   keys, each computing the max score (dot + ALiBi bias) over its
   stride into a per-lane slot; host folds the row max.
2. `rowout_kernel` — one thread per (row, d-col); recomputes the
   scores (O(M·N·d) recompute — fine at verification sizes), folds
   exp-weights and the weighted V sum, normalizes.

Self-check: the CUDA spec's four non-perf cases against an fp64 host
reference — worst 5e-8.

## Bug hit (fixed in-session)

`rowout_kernel` line 57: missing `[]` deref on the q load
(`q.unsafe_offset(...) * k...` — pointer × pointer is a type error).
The parse error points at the multiplication; the fix is the deref.

## Result

```
case 2x2x4 alpha=0.5 ok (worst 5.6e-09)
case 3x4x2 alpha=1.0 ok (worst 4.7e-09)
case 4x8x8 alpha=0.1 ok (worst 8.0e-09)
case 64x128x32 alpha=0.5 ok (worst 5.0e-08)
== attn-w-linear-bias: mojo PASS
PASS attn-w-linear-bias (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh attn-w-linear-bias`.
