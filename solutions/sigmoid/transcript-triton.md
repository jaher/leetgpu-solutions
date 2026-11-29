# sigmoid — Triton transcript

## Goal

LeetGPU #68 (easy), phase 2, Triton path: `Y = sigmoid(X)` fp32 on the
GB10 (sm_121), N up to 50M. atol=rtol=1e-5. `solve(x, y, n)` fills `y`.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

`1.0 / (1.0 + tl.exp(-x))` in the standard masked-tail kernel. The ±1000
test magnitudes exercise exp overflow: IEEE semantics give the correct
tails (x=-1000 → exp(inf) → 1/inf = 0; x=1000 → exp(-inf) = 0 → 1.0).

## Development

First try passed.

## Verification

`python3 harness/test_phase2.py triton sigmoid` → PASS (10 cases:
zeros, ±1/±2, ±10/±100/±1000 overflow tails, 1023/4096/50M random,
1e-5).

## Benchmarks (GB10, sm_121; N=50M, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| pytorch sigmoid(out=) | 1.732 ms | 231 GB/s |
| triton BLOCK=1024 | 1.748 ms | 229 GB/s |

## Teaching pass

- IEEE overflow IS the correct saturation path for sigmoid — no clamping
  needed; the ±1000 cases verify it (a NaN would fail instantly).
- torch.sigmoid is out=-capable (unlike relu/silu) — the library path
  fills the buffer with no copy tax.
