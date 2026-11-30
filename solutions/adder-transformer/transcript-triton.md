# Adder Transformer Inference — Triton transcript (LeetGPU #76)

**Spec**: batched autoregressive decode of a 2-hidden-unit 10-param
transformer; 31 prompt tokens + 11 decode steps; output [B, 11, 10]
logits; tolerance 2e-3 abs + 2e-3 rel vs an fp64 reference. Perf
batch=100000.

## Kernel

`_decode_kernel`: one program per batch element (grid = B, num_warps=1
— the work per element is ~2k scalar flops). The autoregressive decode
is a scalar fp64 loop over 42 positions inside the kernel:

- Prompt tokens (pos < 31): embedding e(d) = [w0 − w1·d², −d], UnitRMS,
  Q/K/V projections, RoPE at ω = 2π/19, attention over the KV cache
  (max-pass + exp-sum pass), gated carry update.
- Decode steps (pos ≥ 31): argmax over the 10 tied-embedding logits of
  the previous hidden state (stored to output), embed the argmax digit,
  same attention recurrence.
- The KV cache lives in a (B, 42, 2) fp64 global scratch (kc/vc
  pointers) — Triton has no mutable local arrays, and the attention
  needs random access across positions; the per-program stores/loads
  are L2-resident.

Everything fp64 except where noted; OM and SCALE pass as constexpr
(host-computed fp64 → float literals).

## Triton-specific issues hit (fixed in-session)

1. **Branch type unification**: `e1 = -d` (fp64, prompt arm) vs
   `e1 = -best` (fp32 literal, decode arm) — "Mismatched type for e1
   between then block (fp64) and else block (fp32)". Fix: explicit
   `(-best).to(tl.float64)`; also dropped a dead `logits_d` assignment.
2. **Loop-carried accumulator types**: `denom`/`at0`/`mx`/`prev0`/
   `prev1` initialized as python floats (fp32) but accumulated in fp64
   — "Loop-carried variable denom has initial type fp32 but is
   re-assigned to fp64". Fix: `tl.full((), value, tl.float64)` for all
   five.

## Result

```
== adder-transformer: triton PASS      (all 3 spec cases)
PASS adder-transformer (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh adder-transformer`.
