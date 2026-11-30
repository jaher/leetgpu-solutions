# Fused MoE SwiGLU — PyTorch (LeetGPU #130, hard)

Target: `python3 harness/test_phase2.py pytorch fused-moe-swiglu`
Result: **PASS, all 6 cases** (fp32-reference-class spec, tol 5e-3 +
5e-4·|ref|).

## Design

Batched per-k with expert-weight gathers: for each k, gather the
expert stacks for all tokens (`wg[e]` → (T, H, I)), bmm the gate and
up projections, SwiGLU, a second bmm against the gathered down stack,
and a weighted accumulate over k into the fp64 accumulator; final
fp32 copy into the output.

## Debugging story

- **47 GB OOM on the perf shape.** The full (T, H, I) fp64 gather
  (4096 × 1024 × 1408 × 8 B) blew the allocation. Fix: token-chunked
  the gather so only (CH, H, I) is live at once, CH = 2^24 / (H·I) ≈
  14 tokens — memory-bounded, and the bmm still runs on-chunk.
- Spec fix: the neg-weights case's `torch.stack([...ones(T),
  ...zeros(T)])` built on CPU (no device=) — moved .cuda() into the
  spec; all case tensors must be on-device.

## Notes

- fp64 math throughout the chain matches the spec's tolerance class;
  the fp32 reference shares the kernel's fp32 rounding at perf shape
  (phase-1 lesson: a DOUBLE reference is stricter than the platform's
  fp32-vs-fp32 comparison on this 3-GEMM chain).
- Statement example verified: [[0.7311, 0], [0, 0.7311]].
