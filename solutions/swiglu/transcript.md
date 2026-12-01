# Transcript — Swish-Gated Linear Unit / SwiGLU (LeetGPU #54, easy)

*Reconstructed from the session's harness output and git history (commit
7b11a42).*

## Goal

LeetGPU challenge 54: with `input` of length N (even) split as
`x1 = input[0..N/2)`, `x2 = input[N/2..N)`:

```
output[i] = silu(x1[i]) * x2[i] = (x1 / (1 + e^(−x1))) * x2
```

Output length N/2. float32, out-of-place. Signature:

```c
extern "C" void solve(const float* input, float* output, int N);
```

Tolerance atol=1e-4, rtol=1e-5. Upstream reference:
`(x1 * sigmoid(x1)) * x2` via `torch.chunk`. Perf N=100k (50k outputs).

## Design

One thread per output element i < N/2; the thread reads `input[i]` (gate
value x1) and `input[i + halfN]` (up value x2). Two coalesced regions; the
second region is offset by halfN — still perfectly coalesced since the offset
is uniform across the warp.

Note the reference order: `(x1 * sigmoid(x1)) * x2` — silu of the **first**
half, gated (multiplied) by the **second** half. Swapping the halves passes
symmetric inputs and fails random ones. The starter confirms: kernel receives
`halfN` and indexes `input[i]` and `input[i + halfN]`.

## Development

```
$ ./harness/test.sh swiglu
== swiglu
PASS
```

First try. Harness: N ∈ {2, 4, 16, 100, 1000, 100000}, inputs uniform
[−100, 100), CPU reference `x1/(1+exp(−x1)) * x2` in double, tolerance
1e-4/1e-5. N=2 checks the single-output case (x1=input[0], x2=input[1]).

## Verification

```
$ ./harness/test.sh swiglu
== swiglu
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Gated activations are two elementwise streams joined by an offset read —
  the whole trick is getting the half-split order right (silu on the first
  chunk, gate on the second).
- The output count is N/2: launching N threads with a `i < halfN` guard is
  the simple form; launching N/2 threads halves idle threads.
- With inputs to ±100, silu(x1) saturates to x1 (positive) or ~0 (negative);
  the product then ranges to ±1e4·... — the 1e-4 absolute + 1e-5 relative
  tolerance accommodates fp32 exp drift at these magnitudes.

## Vectorization round (audit 2026-11-29)

- **Before**: scalar silu(a) * b with two scalar loads per thread.
- **After**: float4 path when `halfN % 4 == 0`; scalar fallback otherwise.
- **Bench** (8M output elems, 50 iters): v1 scalar **0.441 ms** (228.5 GB/s); v2 float4 **0.474 ms** (212.4 GB/s).
- **Verdict**: DRAM-bound; delta noise. float4 kept per mandate.
- **Checklist**: vectorized I/O ✓ (float4, `halfN%4==0`); coalescing ✓; smem tiling n/a; shuffles n/a; tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `halfN % 4 == 0` all-or-nothing gate is replaced by per-stream
bulk+tail INSIDE one kernel (same structure as the geglu round): silu-half
loads and output stores stay 16B-aligned for ANY halfN, so the float4 path
ALWAYS runs over halfN/4*4 outputs; the multiply-half reads fall back to
scalar gathers when halfN % 4 != 0 (misaligned base), plus a <=3-element
scalar tail on one extra thread. 2 of 3 memory streams stay vectorized
for ragged halfN.

Bench (perf shape N=100K and the ragged N=99,998 -> halfN=49,999):
0.0058 ms / 0.0059 ms — latency-dominated at this size, identical. Worst
spot-error 1.2e-07. Harness PASS. bench.cu added.
