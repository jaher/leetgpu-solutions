# geglu — Modular Mojo transcript

## Goal

LeetGPU #65 (easy), phase 2, Mojo path: `out = x1 * gelu(x2)` on the
GB10 via a Mojo GPU kernel (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Two loads (tid, tid+half), gelu via std.math erf, one multiply. Gating
side: SECOND half (opposite of swiglu — noted in the kernel comment).

## Development

One verification-metric lesson: the scaled-error metric (`err/(|want|+
1e-5)`) fails in erf's catastrophic-cancellation tail — for x2 ≈ -6,
fp64 gelu(x2) ≈ -1.1e-8 while fp32 erf rounds to 1.0 exactly (gelu = 0),
giving absolute error ~1e-6 on a ~0 output: scaled error 0.1, allclose
error trivially inside atol=1e-4. Switched the gate to the upstream
allclose form `err <= atol + rtol*|want|` — the correct metric whenever
the reference itself has an absolute-error floor (fp32 erf saturation).

## Verification

`python3 harness/test_phase2.py mojo geglu` → PASS (2 cases: the
statement's [1,1] → 0.8413447 exact, and a 1,000,003-half random payload
with 0 tolerance violations).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the pattern's pace is the Triton number
above (223 GB/s fused, 5.2× the eager path).

## Teaching pass

- erf-based gates have a cancellation tail where fp32 and fp64 differ
  by ~1e-6 ABSOLUTE on ~0 outputs — allclose (atol + rtol*|want|) is
  the only metric that treats this correctly; relative-error metrics
  explode there.
- Read sibling references (swiglu) with a diff mindset: the gating side
  flipped, everything else transferred.
