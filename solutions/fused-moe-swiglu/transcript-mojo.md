# Fused MoE SwiGLU — Mojo (LeetGPU #130, hard)

Target: `python3 harness/test_phase2.py mojo fused-moe-swiglu`
(mojo.py wrapper runs `fused_moe_swiglu.mojo`, which self-verifies
each case against an fp64 host reference)
Result: **PASS, all 5 cases** (statement example, K=2 small, empty
expert, odd dims, moderate 64/128/160/8/2).

## Design

Same two-kernel pair-per-(t,k) split as Triton:
- `gu_kernel` — thread per (t, k, i): fp64 gate/up column dots
  ((E, H, I) layout: wg[e][h, i]), SiLU(g)·u into a Float64 per-pair
  scratch hid[(t·K+k), i].
- `down_kernel` — thread per (t, h): per k, fp64 dot of hid[pair]
  with column h of wdown[e] ((E, I, H) layout), weighted, summed.

fp32 I/O, fp64 accumulation and scratch (the intermediate hid stays
fp64 on device — no fp32 round-trip between the kernels).

## Debugging story

- Missing `from std.math import exp` (fp64 exp is fine once imported;
  the standing rule that floor/ceil need it extends to exp here since
  the device-function file didn't import it).
- Mojo conditional expression `2.0 if a == b else 0.0` types as
  Float64 — assigning into a Float32 buffer needs explicit `Float32(...)`
  at the expression (the cast-once rule again: no implicit
  Float64→Float32 conversion in ternaries).
- Distinct-ids generator for the random cases: candidate walk
  `(t·7 + k·3) % E` advancing by 1 until distinct from the row's
  earlier picks (rows need distinct ids; E ≥ K keeps it terminating).

## Notes

- Statement example verified: [[0.7311, 0], [0, 0.7311]].
- fp32-reference tolerance (5e-3 + 5e-4·|ref|) in the self-check —
  the 3-GEMM chain in fp32 I/O carries the same fp32 noise the
  platform's comparison shares.
- The k-loop in down_kernel is scalar (K ≤ 64), the hid scratch is
  fp64 device memory — both fine; no atomics needed anywhere (each
  output element has exactly one owner thread).
