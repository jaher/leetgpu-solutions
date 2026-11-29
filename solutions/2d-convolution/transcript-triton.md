# 2D Convolution — Triton transcript (LeetGPU #10)

**Spec** (harness/specs/2d-convolution.cu): valid cross-correlation,
stride 1 — `out[r,c] = sum_{i,j} in[r+i,c+j]*k[i,j]`, output
`(H-Kh+1) x (W-Kw+1)`, fp32, tol 1e-4. Perf shape: 3072x3072 input,
15x15 kernel (~2e9 MACs).

## Kernel

One program per (BLOCK_R=32, BLOCK_C=32) output tile. For each kernel
row `i` (runtime loop — kernel dims are runtime args) and each BK=16
chunk of the kernel row (runtime `k_cols`), the program loads a
(BLOCK_R, BLOCK_C, BK) input window and multiplies by the (BK,) kernel
row slice, reducing axis 2 into the fp32 accumulator.

- Grid: `(ceil(out_rows/32), ceil(out_cols/32))`, num_warps=4.
- Masking: row/col/kj masks ANDed into a 3-D mask; other=0.0 so masked
  lanes contribute nothing to the MAC.
- No tl.dot — the reduction axis (BK=16 of a runtime-bounded kernel
  row) is a broadcast-MAC, not a matmul; tf32 precision isn't in play.

## Bugs hit (fixed in-session)

1. **3-D mask broadcast shape**: wrote `rmask[:, :, None]` on a 1-D
   range (making a (32,1) 2-D tensor instead of the intended
   (32,1,1) 3-D), so `&` mixed (32,32,16) with (32,1,16)-ish shapes →
   `arith.andi requires same type`. Fix: `rmask[:, None, None]`,
   `cmask[None, :, None]`, `kjmask[None, None, :]`.

## Reference-precision trap (spec-side, not kernel-side)

`torch.nn.functional.conv2d` in fp32 picked a **TF32 cuDNN path** on
the GB10 for the 3072x3072 case: measured ~3e-3 error vs an fp64 loop
reference, ~30x the 1e-4 bar — while the Triton kernel itself sat at
~1.2e-6 vs fp64 at sampled points. The CUDA harness compares against
an fp64-accumulated host reference, so the phase-2 spec
(harness/specs2/2d-convolution.py) runs its conv2d reference under
`torch.backends.cudnn.flags(allow_tf32=False)` to mirror that bar.
After the fix the kernel passes all 7 cases (3 fixed + 4 random,
largest 3072x3072 k=15x15) at 1e-4.

## Result

```
== 2d-convolution: triton PASS      (all 7 spec cases)
PASS 2d-convolution (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Note the per-exercise suite: `bash tests/run_exercise.sh 2d-convolution`
runs the CUDA bar plus all three phase-2 languages in one command.
