# gelu — Triton transcript

## Goal

LeetGPU #124 (easy), phase 2, Triton path: `Y = GELU(X)` with the EXACT
erf formulation (`approximate="none"` — NOT tanh), atol=rtol=1e-5, on
the GB10 (sm_121). Perf N=50M. `solve(x, y, n)` fills `y`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

`0.5 * x * (1 + tl.erf(x * 0.7071067811865476))` — one special-function
call per element inside the standard masked-tail elementwise kernel.

## Development

First try passed. The tanh approximation was never tried for the
solution (it's 1e-3-off — fails 1e-5 by construction; noted as the
reason the erf path is mandatory).

## Verification

`python3 harness/test_phase2.py triton gelu` → PASS (9 cases: fixed
patterns incl. ±50 magnitudes and zeros, 1023/4096/50M random, 1e-5 vs
torch's erf gelu).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| F.gelu (allocates) | 1.730 ms | 231 GB/s |
| triton erf | 1.746 ms | 229 GB/s |
| pytorch copy_(gelu) | 3.573 ms | 112 GB/s |
| CUDA v1 (phase-1) | — | ~230 GB/s |

## Teaching pass

- `tl.erf` is device-accurate enough for the exact-gelu tolerance
  (fp32-vs-fp32 at 1e-5 passes; the Mojo-vs-fp64-host check needed a
  looser 1e-4 scaled gate — see the mojo transcript).
- GELU is a 2-stream op with one transcendentAL: the DRAM peak still
  binds (229 vs 231 GB/s for the library kernel).
- approximate="none" vs "tanh" is a 1e-3-class difference — always
  check which formulation the reference uses before writing the kernel.
