# Gaussian Blur — PyTorch transcript (LeetGPU #28)

**Spec**: conv2d SAME padding (k//2), single channel, arbitrary
kernel; tol 1e-3; perf 512x512, 7x7.

## Implementation

Explicit SAME-pad then VALID conv, exactly the reference formula:
`F.pad(inp, (pw, kw-1-pw, ph, kh-1-ph))` then `F.conv2d` with the
(1,1,Kh,Kw) kernel view — this handles even kernel dims correctly
(k//2 shift with kw-1-pw right-pad), which `padding=` in conv2d
(symmetric) would not for even kernels. conv runs under
`cudnn.flags(allow_tf32=False)` (the TF32-conv trap from #10/#11);
output via `copy_`. All 6 spec cases pass, including the 33x40 k=4x6
even-kernel case.

## Result

```
== gaussian-blur: pytorch PASS      (all 6 spec cases)
PASS gaussian-blur (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh gaussian-blur`.
