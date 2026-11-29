# 3D Convolution — PyTorch transcript (LeetGPU #11)

**Spec**: valid 3-D cross-correlation stride 1, fp32, tol 1e-4; perf
shape 256x128x128 input with a 5x5x5 kernel.

## Implementation

`F.conv3d` on (1,1,D,R,C) / (1,1,Kd,Kr,Kc) views, result copied into
the out buffer via `copy_` (no out= form).

## TF32 again — now in conv3d

The initial no-flags version failed cases 2-4: fp32 `F.conv3d` on this
arch uses a **TF32 cuDNN path** — measured 5.4e-3 max error vs an fp64
reference on the 256x128x128 case. Adding
`torch.backends.cudnn.flags(allow_tf32=False)` around the conv drops
it to ~3.4e-6 (fp32-exact class). Identical trap to 2d-convolution
(#10); the fix is now the standard pattern for every conv/matmul-based
phase-2 solution on this repo:

```python
with torch.backends.cudnn.flags(allow_tf32=False):
    ref = F.conv3d(...)
out.copy_(ref.view_as(out))
```

## Result

```
== 3d-convolution: pytorch PASS     (all 6 spec cases)
PASS 3d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 3d-convolution`.
