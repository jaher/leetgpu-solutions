# Sparse Matrix-Vector Multiplication — Triton transcript (LeetGPU #18)

**Spec**: `y = A·x` where A is a **dense M×N row-major buffer** (nnz is
informational only); the reference is a dense matvec. tol 1e-3. Perf
shape M=1000, N=10000 with ~65% zeros (350k nnz).

## Kernel

One program per row; 256 lanes stride the row's N elements (coalesced
fp32 sectors), accumulating into a (256,) fp32 vector; `tl.sum`
reduces at the end — the Triton analogue of the phase-1 warp-shuffle
kernel, with the block-level reduce replaced by tl.sum. BLOCK=1024
lanes per program, num_warps=8. tl.dot is not applicable (the "B
matrix" is a vector — no second axis to form a matmul).

## Bug hit (fixed in-session)

First version computed `base = row * N` but loaded `a_ptr + i` — the
row offset never entered the address, so every row of y got row 0's
value (y = [59.49, 59.49, 59.49], ref = [59.49, 7.88, 49.40]). Fixed
to `a_ptr + base + i + lanes`. Lesson: when a kernel has a per-program
base offset, the FIRST failing check on a multi-row case is enough to
catch it — the dense tiny cases fail identically to the perf case.

## Result

```
== sparse-matrix-vector-multiplication: triton PASS   (all 8 spec cases)
PASS sparse-matrix-vector-multiplication (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh sparse-matrix-vector-multiplication`.
