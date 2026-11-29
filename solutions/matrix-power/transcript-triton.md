# Matrix Power — Triton transcript (LeetGPU #37)

**Spec**: output = input^P, N×N fp32, P ≥ 1; tol 1e-3 (compare_f).
Perf N=512, P=3. Cases: (2,1) passthrough, (3,2), (4,3), (8,5), (32,7),
(64,3).

## Structure

Binary exponentiation with repeated GEMMs. Each multiply is the
matrix-multiplication winner: 64×64 tiles, BK=32, `tl.dot(...,
input_precision="ieee")` — fp32 **ieee** is mandatory here (the tf32
default fails 1e-3 once values grow under powers; same rule as #2).
P=1 is the identity passthrough (result starts at I; the while loop
multiplies `result` only when the low bit is set — with P=1 that's one
`I·A` multiply; an explicit `copy_` shortcut would work too).
Scratch ping-pongs between fresh `torch.empty` GEMM outputs.

## Result

```
== matrix-power: triton PASS           (all 6 spec cases)
PASS matrix-power (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh matrix-power`.
