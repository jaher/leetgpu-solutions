# MoE Top-K Gating — Mojo transcript (LeetGPU #67)

**Spec**: per-row top-k desc + stable ties + softmax over k; weights
1e-4, indices exact.

## Kernels

- `rowmax_kernel` — one block per row, 64 lanes stride the row's
  columns (mask-aware), per-lane slot max; host fold per round.
- `firstidx_kernel` — one block per row; each lane reports the first
  unmasked column attaining the row max within its stride; host picks
  the global lowest candidate. Mask lives in a device buffer updated
  from the host each round (E small — the copy cost is trivial).
- Softmax over the k selected logits on the host (fp64).

Self-check: the CUDA spec's four non-perf cases against a host
insertion sort keyed by (−val, idx) — exact indices, zero mismatches.

## Result

```
case M=1 E=3 k=1 ok (bad 0)
case M=2 E=4 k=2 ok (bad 0)
case M=3 E=8 k=3 ok (bad 0)
case M=64 E=64 k=2 ok (bad 0)
== moe-topk-gating: mojo PASS
PASS moe-topk-gating (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh moe-topk-gating`.
