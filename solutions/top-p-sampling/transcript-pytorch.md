# top-p-sampling — PyTorch transcript

## Goal

LeetGPU #60 (medium), phase 2, pure-torch path: deterministic top-p
sampling on the GB10; `solve(logits, p, seed, sampled_token, v)` fills
the int32 token. No custom CUDA.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, capability (12,1)).

## Design

The reference chain verbatim: softmax, stable descending sort, cumsum,
searchsorted cutoff, PCG-hash uniforms, exponential race in double.
The exact-compare contract makes "the same math" the only correct
implementation.

## Development

Single pass.

## Verification

`python3 harness/test_phase2.py pytorch top-p-sampling` → PASS (7
cases, exact token match).

## Benchmarks (GB10, sm_121; vocab 50000, 50-run mean)

| variant | time |
|---|---|
| pytorch full chain — kept | 0.296 ms |
| triton softmax + lib tail | 0.335 ms |

## Teaching pass

- For bit-exact sampling chains, the library path IS the solution —
  custom kernels must reproduce every tie-break and rounding.
- torch.sort's `stable=True` (descending) keeps equal-probability
  tokens in increasing index order — the contract's tie rule.
