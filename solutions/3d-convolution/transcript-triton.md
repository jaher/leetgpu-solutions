# 3D Convolution — Triton transcript (LeetGPU #11)

**Spec**: valid 3-D cross-correlation, stride 1, depth-major layout —
`out[z,y,x] = sum_{dz,dy,dx} in[z+dz,y+dy,x+dx]*k[dz,dy,dx]`, output
`(D-Kd+1)x(R-Kr+1)x(C-Kc+1)`, fp32, tol 1e-4 (spec says 1e-5; the CUDA
harness uses compare_f 1e-4). Perf shape: 256x128x128 input, 5x5x5
kernel (~1e9 MACs).

## Kernel

One program per (BLOCK_D=4, BLOCK_R=16, BLOCK_C=32) output tile —
chosen to give each program a 4-row-contiguous-column span (32 floats
= 128 B sectors) while keeping the (BD, BR, BK) window tile small.
Accumulates over the runtime kernel dims: outer dz/dy loops (runtime
bounds), inner dx in BK=16 chunks with a 4-D (BD, BR, BC, BK) masked
window load and broadcast-MAC reduce on axis 3. No tl.dot — no tf32
concerns (the whole thing is fp32 FMA traffic).

Grid: `(ceil(out_d/4), ceil(out_r/16), ceil(out_c/32))`, num_warps=4.
Mask identity: `mr = (z & r) & c` computed once outside the loop, then
ANDed with the per-chunk kd mask.

## Result

First compile passed all 6 spec cases (3 fixed + 3 random, largest
256x128x128 k=5x5x5) — the 2-D mask-ordering lesson
(`[:, None, None]` axis placement, from 2d-convolution) applied
directly; no in-session kernel bugs.

```
== 3d-convolution: triton PASS
PASS 3d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-convolution`.
