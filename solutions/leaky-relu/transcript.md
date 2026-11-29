# Transcript — Leaky ReLU (LeetGPU #23, easy)

*Reconstructed from the session's harness output and git history (commit
2274ad6).*

## Goal

LeetGPU challenge 23: `f(x) = x` if `x > 0`, else `0.01·x`, elementwise,
float32, out-of-place, N up to 50M. Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

The slope α = 0.01 is **hardcoded in the challenge** (no slope argument).
Tolerance atol=rtol=**1e-6** (tighter than relu's 1e-5 — the reference is
`x` vs `0.01*x`, exact in binary for the multiply by 0.01 up to one ulp).

## Design

Same elementwise pattern as relu with the leak branch. One subtlety: the
spec's formula is `αx` for `x ≤ 0` (per the HTML), i.e. at x=0 both branches
give 0. Using `x > 0 ? x : 0.01f*x` matches `torch.nn.functional.leaky_relu`
default slope 0.01 at 0 either way.

The multiply `0.01f * x` vs. the reference's `0.01 * x` in torch: 0.01 is not
exactly representable; both CUDA and torch use the same nearest-float32
constant, and the harness reference computes in float — so equality holds to
within a ulp, inside the 1e-6 tolerance.

## Development

The slope value had to be confirmed from the challenge source (the HTML and
challenge.py both state α = 0.01; the solution deliberately does not take it
as a parameter):

```
$ grep -n "0.01\|alpha" /tmp/leetgpu-challenges/challenges/easy/23_leaky_relu/challenge.py | head -3
challenge.py:21:        # Apply Leaky ReLU: f(x) = x if x > 0, else 0.01 * x
challenge.py:22:        alpha = 0.01
```

```
$ ./harness/test.sh leaky-relu
== leaky-relu
PASS
```

First try after confirming the slope. Harness: N ∈
{1,2,3,5,16,255,1024,10000,50000000}, inputs uniform [-1000,1000), CPU
reference `h[i] > 0 ? h[i] : 0.01f*h[i]`, tolerance 1e-6/1e-6.

## Verification

```
$ ./harness/test.sh leaky-relu
== leaky-relu
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- The negative half multiplies by 0.01: for x near −1000, `0.01·x ≈ −10` and
  any deviation from the reference's constant would blow a 1e-6 tolerance —
  this is why the constant must be the *same* float 0.01f, not a compile-time
  recomputation.
- The tighter 1e-6 tolerance (vs. relu's 1e-5) is a hint that the reference
  is a pure elementwise op with no reduction error to absorb.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar one-thread-per-element, `x > 0 ? x : 0.01x`.
- **After**: float4 path when `N % 4 == 0`; scalar fallback otherwise.
- **Bench** (32M elements, 128 MB in + 128 MB out, 50 iters): v1 scalar **1.158 ms** (231.8 GB/s); v2 float4 **1.183 ms** (227.0 GB/s).
- **Verdict**: both at DRAM streaming peak (~232 GB/s); delta is noise. float4 kept per vectorized-I/O mandate (4x fewer memory instructions).
- **Checklist**: vectorized I/O ✓ (float4, `N%4==0`); coalescing ✓; smem tiling n/a; shuffles n/a; tensor cores n/a.
