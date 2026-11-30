# Fused Mamba-2 SSD Scan — Mojo (LeetGPU #154, hard)

Target: `python3 harness/test_phase2.py mojo fused-mamba2-ssd-scan`
(mojo.py wrapper runs `fused_mamba2_ssd_scan.mojo`, which
self-verifies each case against an fp64 host reference)
Result: **PASS, all 5 cases** (statement example, tiny multi-head,
dt-extreme, moderate, perf-like 2/128/16/32/4/64).

## Design

Two kernels over the observation that state elements S[p, s] are
INDEPENDENT scalar recurrences:
- `scan_kernel` — thread per (b, h, p, s): walks t, softplus/decay/
  rank-1 update in fp64 scalars, writes the full state TRAJECTORY to
  an fp64 scratch S[b, t, h, p, s].
- `readout_kernel` — thread per (b, t, h, p): fp64 fold of the
  scratch row with C_t, + D[h]·x, silu gate, store.

## Debugging story (the two-head bug of the session)

1. **Thread-space/guard mismatch in scan_kernel (the crash).** The
   thread space is (b, h, p, s) — size Bt·H·P·N — but the guard and
   grid were sized Bt·seq·H·P·N (seq belongs to the INNER loop, not
   the thread space). Threads t ≥ Bt·H·P·N decoded b = t // (N·P·H)
   way past the batch → OOB reads AND writes → CUDA_ERROR_ILLEGAL_
   ADDRESS once the OOB offsets escaped allocated memory (~1M
   threads; smaller cases silently corrupted adjacent buffers and
   still "passed"). Bisected with standalone kernels (no-store passed
   vacuously via dead-code elimination; flat-t store passed;
   store-only at computed offsets passed; reads+computed store
   crashed) until the decode fell out. Fix: guard and grid sized
   Bt·H·P·N.
   *The earlier readout had the same disease (guard missing Bt —
   batch-1 outputs stayed zero); fixed by passing Bt explicitly
   (the #115 leftover-hardcode rule).*
2. UInt64 LCG arithmetic stays integral through `/ 1000.0` — explicit
   `Float64(...)` casts at every fp consumption site (standing rule).
3. `s = 0` after an edit removed its `var` declaration — Mojo needs
   the full `var s: Int = 0`.

## Notes

- The scratch trajectory costs b·seq·H·P·N·8 B (268 MB at the real
  perf shape) — fine at the spec's scaled shapes; a chunked-SSD form
  would avoid it at full scale.
- Statement example verified exactly; dt-extreme exercises
  softplus(30) and exp(−480) → 0.
