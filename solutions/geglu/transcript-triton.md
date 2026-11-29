# geglu — Triton transcript

## Goal

LeetGPU #65 (easy), phase 2, Triton path: `out[i] = x1[i] * gelu(x2[i])`
(x1 = input[:N/2], x2 = input[N/2:], exact erf gelu) fp32 on the GB10
(sm_121). atol=rtol=1e-4. Perf N=1M. `solve(inp, out, n)` fills `out`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Same two-load structure as swiglu — with the gating side FLIPPED: here
the SECOND half (x2) goes through gelu and the FIRST half (x1) is the
linear gate. SwiGLU was silu(x1)*x2; GeGLU is x1*gelu(x2). Getting this
backwards passes symmetric random tests only by luck (both halves are
uniform) — the fixed-value cases catch it.

## Development

First try passed (the reference_impl was read carefully after the
swiglu round flagged the asymmetry).

## Verification

`python3 harness/test_phase2.py triton geglu` → PASS (7 cases: the
statement's [1,1], asymmetric fixed values, 16 zeros, ±80, 1024/4096/1M
random, 1e-4 tolerance).

## Benchmarks (GB10, sm_121; N=100M input, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 2.694 ms | 223 GB/s |
| reference copy_ (eager) | 13.960 ms | 43 GB/s |
| pytorch composed | 14.884 ms | 40 GB/s |

## Teaching pass

- SwiGLU vs GeGLU differ ONLY in which half is gated — read the
  reference_impl every time; sibling challenges in the same family are
  where copy-paste bugs live.
- 5-kernel eager composition (erf/mul/add/mul/copy) can't beat the
  reference's own eager chain — both ~40 GB/s; the fused kernel is 5.2×.
