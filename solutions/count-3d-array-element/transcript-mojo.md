# Count 3D Array Element — Mojo transcript (LeetGPU #45)

**Spec**: count of input == P over N×M×K int32; exact; perf 125M.

## Kernel

`lane_count_kernel` — the #44 chunked scheme with the chunk-bound fix
already applied: block pid owns [pid·65536, min(+65536, total)), 256
lanes stride within the chunk, per-lane int32 slots, Int64 host fold.
Exact at every case, including 500³ (62499205 == want).

## Result

```
case 1x2x3 P=2 ok
case 2x1x1 P=9 ok
case 64x64x64 P=3 ok
case 500x500x500 P=2 ok (exact)
== count-3d-array-element: mojo PASS
PASS count-3d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-3d-array-element`.
