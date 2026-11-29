# Gaussian Blur — Triton transcript (LeetGPU #28)

**Spec**: conv2d with SAME padding (k//2), single channel, arbitrary
kernel values — `out[r,c] = sum_{i,j} in[r+i-ph, c+j-pw]*k[i,j]`, zero
outside; ph=kh//2, pw=kw//2. tol 1e-3. Perf: 512x512, 7x7.

## Kernel

Same structure as 2d-convolution (#10) with the shifted window: one
program per (32,32) output tile, kernel-row loop over runtime `kh`,
kernel-column chunks of BK=16, (BLOCK_R, BLOCK_C, BK) masked window
loads (in-row AND in-col bounds guards per element — the padding
means the window crosses the array edge), broadcast-MAC reduce.
No tl.dot, no tf32 exposure. Grid `(ceil(H/32), ceil(W/32))`,
num_warps=4.

First compile passed all 6 spec cases — the 2d-convolution mask-order
lesson transferred directly.

## Result

```
== gaussian-blur: triton PASS       (all 6 spec cases)
PASS gaussian-blur (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh gaussian-blur`.
