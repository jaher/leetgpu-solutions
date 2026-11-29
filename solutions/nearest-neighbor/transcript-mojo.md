# Nearest Neighbor — Mojo transcript (LeetGPU #38)

**Spec**: indices[i] = argmin_{j≠i} |p_i − p_j|²; exact; ties → lowest
j; perf N=10000.

## Kernel

`nn_kernel`: one thread per query point i scanning all j with strict
`<` (first-seen wins → lowest index on ties) — the direct analogue of
the phase-1 CUDA kernel; O(N²) work with broadcast reads across the
thread block (all threads read the same points[j] at loop iteration j,
L2-served).

Self-check: `run_case[n]` over the CUDA spec's shapes up to N=1000
(the 10000 perf shape is covered by the Python harness through the
Triton/PyTorch paths), each against the same O(N²) fp32/fp64 host
scan — all exact (integer indices, zero mismatches).

## Result

```
case n=2 ok (bad 0)
case n=3 ok (bad 0)
case n=10 ok (bad 0)
case n=100 ok (bad 0)
case n=1000 ok (bad 0)
== nearest-neighbor: mojo PASS
PASS nearest-neighbor (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh nearest-neighbor`.
