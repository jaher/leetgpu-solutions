# Fused MoE SwiGLU — Triton (LeetGPU #130, hard)

Target: `python3 harness/test_phase2.py triton fused-moe-swiglu`
Result: **PASS, all 6 cases, first try** (fp32-reference-class spec,
`harness/specs2/fused-moe-swiglu.py`, tol 5e-3 + 5e-4·|ref|).

## Design

Two kernels over per-(t,k) pairs — the MoE scratch granularity rule:
any per-token intermediate of an expert computation is indexed by the
(token, expert) PAIR, not the token (tokens with K > 1 route through
multiple experts whose work runs concurrently).

- `_gu_kernel[(T, K, I)]` — thread per (t, k, i): fp64 dots of x[t]
  with the expert's gate/up COLUMNS (the (E, H, I) row-major layout is
  read as wg[e][h, i] — column i of expert e), SiLU(g)·u, stored to
  hid[(t·K+k), i].
- `_down_kernel[(T, H)]` — thread per (t, h): per k, fp64 dot of
  hid[pair] with column h of wdown[e] ((E, I, H) layout), weighted by
  topk_weights and accumulated over k; output[t, h].

## Notes

- No grouping/counting-sort machinery at spec shapes: the phase-1 CUDA
  version grouped (t,k) pairs by expert so 17 MB of weights streams
  once; the column-form kernels re-read the expert weight columns per
  (t,k) pair but the L2 absorbs it at these shapes, and the thread
  count (T·K·I = 11.5M at perf shape) fills the machine.
- ids loaded per thread and widened `.to(tl.int64)` before the weight
  base-offset multiply (E·H·I = 16·1024·1408 > 2^31 in bytes at fp64
  widths of the intermediate math — the int32 base would wrap).
- SiLU as g·sigmoid(g) with sigmoid = 1/(1+exp(−g)) — tl.math.tanh is
  missing in Triton 3.8.0; the exp form is direct.
- Statement example verified: [[0.7311, 0], [0, 0.7311]] (SiLU(1) =
  0.7311 hand-checked, including the K=1 weight asymmetry 1.0/0.5).
