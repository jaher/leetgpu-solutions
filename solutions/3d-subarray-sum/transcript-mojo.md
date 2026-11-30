# 3D Subarray Sum — Mojo transcript (LeetGPU #49)

**Spec**: sum over the 3-D window, int32 exact; layout
`((d*m)+r)*k+c`; perf 500³.

## Kernel

`line_sum_kernel`: one block per (depth, row) line — pid decoded as
`d = sd + pid // nrows`, `r = sr + pid % nrows`; 256 lanes stride the
column window; per-lane Int64 slots at `pid·256 + lane` (the LINE
OFFSET — the #48 slot-index rule); Int64 host fold. Int64 address math
in-kernel ((d·m+r)·k+c reaches 1.25e8).

Self-check: the CUDA spec's 2×2×2 fixed shapes, a random 64³ window,
and the full 500³ perf window (sum 731939124 — exact). All #48 bugs
(missing offset, one-slot race, OOB slot index) pre-fixed by the
conventions.

## Result

```
case 2x2x2 d[0,1] r[0,1] c[0,1] ok
case 2x2x2 d[1,1] r[0,1] c[0,1] ok
case 64x64x64 ok
case 500x500x500 ok (exact)
== 3d-subarray-sum: mojo PASS
PASS 3d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-subarray-sum`.
