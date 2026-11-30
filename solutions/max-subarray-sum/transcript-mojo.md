# Max Subarray Sum — Mojo transcript (LeetGPU #51)

**Spec**: max over windows of EXACTLY W elements; exact; perf N=50000,
W=25000.

## Kernels

- `chunk_sums_kernel` — per-chunk lane-slot sums of the source (built
  for symmetry with the #44/#48 template; the prefix array itself is
  built host-side by a plain Int64 cumsum over the source values, which
  is simpler and exact).
- `win_max_kernel` — one block per chunk of window-END positions;
  `win = cs[i] − (cs[i−W] if i ≥ W else 0)`; per-lane Int64 max slots;
  host folds the max.

Self-check: N=5/W=2 fixed, N=10000/W=137 random, N=50000/W=25000 perf
shape — each against the host sliding-window reference, exact.

## Bug hit (fixed in-session)

The first `win_max_kernel` read `cs[i−W]` unconditionally — at
i = W−1 that's `cs[−1]`: CUDA_ERROR_ILLEGAL_ADDRESS, whole-process
crash. Fixed with the `i >= w` guard (the Triton mask did this
implicitly via `mask=imask & (im >= 0), other=0`). Rule: a subtractive
index `i − W` at a window boundary needs the same guard on the device
as the masked load does in Triton.

## Result

```
case len=5 W=2 got 10 ok
case len=10000 W=137 got 155 ok
case len=50000 W=25000 got 813 ok
== max-subarray-sum: mojo PASS
PASS max-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh max-subarray-sum`.
