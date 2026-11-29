# 2D Convolution — PyTorch transcript (LeetGPU #10)

**Spec**: valid cross-correlation stride 1, fp32, tol 1e-4; perf shape
3072x3072 input with a 15x15 kernel.

## Implementation

`F.conv2d` on reshaped (1,1,H,W) / (1,1,Kh,Kw) tensors — cuDNN picks
the implicit-GEMM path; result copied into the out buffer via
`copy_` (conv2d has no out= form).

## The one real issue: TF32 inside cuDNN

The first version failed the 3072x3072 case: `F.conv2d` in default
mode used a **TF32** cuDNN path — ~7e-3 max error vs an fp64 reference
(6663130 of 9351364 elements past the 1e-4 bar). The CUDA harness
compares against an fp64 host reference, so TF32 is disqualifying,
same trap as Triton's tl.dot tf32 default (matrix-multiplication) and
`torch.matmul` (see gemm/bmm notes).

Fix: run the conv under `torch.backends.cudnn.flags(allow_tf32=False)`
inside `solve` — measured error drops to ~6e-6 (fp32-exact class).
The phase-2 spec uses the same guard for its reference check, so
neither side of the comparison is TF32-contaminated.

## Result

```
== 2d-convolution: pytorch PASS     (all 7 spec cases)
PASS 2d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-convolution`.
