# INT8 Quantized MatMul — Triton transcript (LeetGPU #32)

**Spec**: `C = clamp(rint((A-zA)(B-zB)·sA·sB/sC)+zC, -128, 127)`; rint =
round-half-to-even; the product sum accumulates int32-exact. Perf
M=8192, N=4096, K=2048 (68.7 G MACs).

## Kernels

Three Triton kernels, mirroring the phase-1 dp4a+epilogue design:

1. `_rowsum_kernel` / `_colsum_kernel` — int32 row sums of A (per row,
   1024 lanes strided) and col sums of B; feed the algebraic zero-point
   correction `sum (a-zA)(b-zB) = S - zB·sa[i] - zA·sb[j] + K·zA·zB`,
   which keeps the GEMM path on raw int8 (no int16 staging — a-zA
   spans [-255,255] and overflows int8).
2. `_qmm_kernel` — 64x64x64 tiles, `tl.dot(a, b, acc, out_dtype=
   tl.int32)` on int8 operands (tensor-core IMMA, int32-exact), then
   the epilogue: correction, `corr.to(tl.float32) * scale`,
   `tld.rint` (libdevice round-half-to-even — `tl.round` does not
   exist in Triton 3.8), +zC, clamp, store int8.

## Debugging detour (recorded for posterity)

While isolating a suspected flakiness I added an **unmasked fp32 debug
store** to the kernel — it wrote past the (64,96) debug buffer for the
second column tile (rn up to 127 > 96) and corrupted adjacent
allocations, which LOOKED like a nondeterministic kernel bug (8 vs 24
bad cells across runs, changing cell sets per codegen). Removing the
debug store made every "flaky" symptom vanish: the kernel was exact
all along; the earlier "holes" were cells whose true output happened
to equal the sentinel I filled with (55, then -99). Lesson doubled
down: never store unmasked with a runtime tile wider than the tensor,
and never debug with a sentinel inside the output value range — use
int8 min (-128 has real collisions too; a separate canary tensor is
the honest tool).

## Reference semantics (spec-side)

The CUDA harness computes its `want` through the **fp32 path**
(`(float)corr * (sA·sB/sC)` then `rintf`), with a ±1 allowance. An
fp64 reference is stricter and marks 11 cells at the 64x96x128 case
wrong that the real harness accepts; the phase-2 spec computes the
fp32-path reference plus a ±1 allowance exactly where the fp32-scaled
value sits on a .5 edge (vs the int64-exact value). The crafted
half-to-even case (5/2 → 2, not 3) still rejects wrong rounding, and
the clamp case rejects 126.

## Result

```
== int8-quantized-matmul: triton PASS   (all 6 spec cases)
PASS int8-quantized-matmul (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh int8-quantized-matmul`.
