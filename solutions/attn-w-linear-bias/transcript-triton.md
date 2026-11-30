# Attention with Linear Biases — Triton transcript (LeetGPU #55)

**Spec**: attn = softmax_dim1(Q·K^T/sqrt(d) + alpha·(m−n))·V; tol 1e-3
(compare_f). Perf M=N=2048, d=1024, alpha=0.5. Cases: (2,2,4,0.5),
(3,4,2,1.0), (4,8,8,0.1), (64,128,32,0.5), (256,256,256,0.5).

## Kernel

Flash-style online softmax (the softmax-attention #6 structure) with
the ALiBi bias folded into the score: `s = dot(q,k)·scale + alpha·(mq
− nk)` computed inside the key loop — no separate bias materialization.
- Grid `(ceil(M/64), ceil(d/64))`; the d-axis is split BD=64 wide so
  the (BM, BD) accumulator stays in registers; each program recomputes
  the full (BM, BN) score block per d-block (the recomputation cost is
  d/64× — the price of the split accumulator, fine at these sizes).
- `tl.dot(..., input_precision="ieee")` everywhere — fp32 ieee (the
  1e-3 bar tolerates tf32 here, but ieee keeps parity with the fp64
  reference at zero cost for these sizes).
- Online recurrence: m_new = max(m_i, rowmax(s)); p = exp(s − m_new);
  l = l·exp(m_i−m_new) + Σp; acc = acc·exp(m_i−m_new) + P·V; final
  `acc / l`.
- Masked key columns get s = −inf before the max (the `other`-flows-
  into-math rule).

All 5 spec cases pass (largest 256×256×256).

## Result

```
== attn-w-linear-bias: triton PASS     (all 5 spec cases)
PASS attn-w-linear-bias (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh attn-w-linear-bias`.
