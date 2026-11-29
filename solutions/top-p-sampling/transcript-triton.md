# top-p-sampling — Triton transcript

## Goal

LeetGPU #60 (medium), phase 2, Triton path: deterministic top-p
sampling — softmax → stable descending sort → cumsum → searchsorted
nucleus cutoff → PCG-hash uniforms → exponential race argmax. Exact
int32 compare (the chain is fully deterministic). Perf vocab 50000.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

Split: the GPU-heavy stage (softmax over 50k logits) uses the #5
softmax structure (4 kernels: max partials, small-max, exp-sum partials,
normalize); the selection tail (stable sort, cumsum, searchsorted, PCG
race) runs on torch — Triton has no sort primitive, and at vocab 50k
the sort is a small fraction of the work. The exp-sum partials reduce
happens host-side (part.sum()) between the expsum and normalize
kernels.

## Development

First draft had a dead `_norm_kernel` call with the unreduced s (0.0)
left in from an edit — cleaned up. The pipeline passes exactly: the
PCG hash and exponential race reproduce the reference bit-for-bit
when the probs are identical.

## Verification

`python3 harness/test_phase2.py triton top-p-sampling` → PASS (7
cases: fixed logits, randn scales ×1/×3/×5, the peaked [10, 0×49]
case, linspace, and the 50k perf shape — exact token match).

## Benchmarks (GB10, sm_121; vocab 50000, 50-run mean)

| variant | time |
|---|---|
| pytorch full chain | 0.296 ms |
| triton softmax + lib tail | 0.335 ms |

The custom softmax kernels don't beat torch's fused softmax at this
size (the 4-launch overhead dominates); the sort+cumsum tail is the
same in both.

## Teaching pass

- Deterministic-sampling contracts pin EVERY step: stable sort order,
  PCG hash arithmetic (uint32 wraparound), u = (bits + 0.5)/2³² in
  double, and the exponential race in double. Any deviation changes
  the token.
- Triton has no sort: the honest split is custom-kernel softmax +
  library selection tail.
- The exp-sum partials reduce between kernels (host part.sum()) is
  the same trade the #5 softmax made.
