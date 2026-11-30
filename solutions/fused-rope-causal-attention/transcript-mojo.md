# Fused RoPE Causal Attention — Mojo (LeetGPU #153, hard)

Target: `python3 harness/test_phase2.py mojo fused-rope-causal-attention`
(mojo.py wrapper runs `fused_rope_causal_attention.mojo`, which
self-verifies each case against an fp64 host reference)
Result: **PASS, all 9 cases** (statement example, single token, S=7,
GQA 2/2, arbitrary angles, GQA 8/2, d=34, base 500k, moderate
perf-like 16/4/1024/64).

## Design

`rope_ca_kernel` — thread per (i, h, d) with deterministic redundancy
(the flash-decoding pattern): every thread recomputes ALL scores with
the full-D dot (q[e] rotated with row i, k[e] with row j, per term —
freq e%half, partner (e+half)%D, sign −1/+1 by half), two fp64 passes
(max; then z + THIS thread's V lane), final divide. No vector state,
no local arrays.

## Debugging story

- First draft tried a thread-per-(i, h) design with a scalar pair-dot
  (`d < pd` lanes own the pair) — but the two-pass softmax needs the
  max/z on EVERY thread, and z was only added by lane d == 0 → inf
  outputs on all d ≠ 0 lanes (statement case caught it instantly).
  Rewrote to (i, h, d) with full-redundancy scores; z is per-thread
  and identical by construction.
- `sin(UInt64-derived ang)` — the LCG expression stayed integral;
  explicit `Float64(...)` cast before cos/sin (fp64 trig is fine,
  fp32-only is the OTHER direction — this was a dtype-promotion miss).
- `pow` needs the std.math import (fp64 geometric tables
  base^(-2j/d)).

## Notes

- Every thread's z is identical (same score set) — no cross-lane
  communication needed; the divide is well-defined on all lanes.
- Arbitrary-angle tables (kind 2) guard against any cos/sin factoring
  shortcut; d=34 (even, non-bucket) pins the partner mod.
- Statement example verified exactly.
