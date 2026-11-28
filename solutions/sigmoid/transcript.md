# Transcript — Sigmoid Activation (LeetGPU #68, easy)

*Reconstructed from the session's harness output and git history (commit
f5cd184).*

## Goal

LeetGPU challenge 68: `Y = 1 / (1 + e^(−X))` elementwise, float32, out-of-place,
N up to 50M. Signature:

```c
extern "C" void solve(const float* X, float* Y, int N);
```

Tolerance atol=rtol=1e-5. Perf inputs uniform in [−10, 10]; functional tests
include magnitudes to ±1000.

## Design

Elementwise pattern with `expf`. Range behavior:
- x = −1000: `expf(1000)` = inf → `1/(1+inf)` = 0 ✓ (correct limit)
- x = +1000: `expf(−1000)` = 0 → 1 ✓
- The inf path is well-defined in IEEE; no special-casing needed.

One deviation risk: `__expf` (fast math intrinsic) has ~2 ulp error and —
critically — flushes differently at extremes. The plain `expf` was used to
stay bit-compatible with the 1e-5 tolerance at ±1000 without special cases.

## Development

```
$ ./harness/test.sh sigmoid
== sigmoid
PASS
```

First try. Harness: N ∈ {1, 4, 16, 255, 1024, 10000, 50000000} uniform
[−10,10), plus a fixed extreme case {1000, −1000, 100, −100, 0, 20, −20, 50}
checking the saturation limits explicitly. CPU reference in float.

## Verification

```
$ ./harness/test.sh sigmoid
== sigmoid
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Sigmoid is the canonical "trust IEEE at the extremes" kernel: exp(+big) →
  inf → 1/inf → 0 is the *correct* answer, no branch needed. The explicit
  ±1000 test case exists to punish `__expf` variants that misbehave on
  overflow (some fast-math paths return NaN for exp(inf) edge cases).
- The 50M-element perf shape makes this purely bandwidth-bound; nothing to
  tune.
