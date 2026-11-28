# Transcript — 3D Subarray Sum (LeetGPU #49, medium)

Family solution — the kernel and design discussion are shared with
solutions/subarray-sum/transcript.md. This problem's shape: N×M×K
(depth-major), warp-per-(depth,row) pair with grid-stride over the pair
space, column walk [S_COL..E_COL].

```
$ ./harness/test.sh 3d-subarray-sum
== 3d-subarray-sum
PASS
```

Cases: full 2×2×2, single-depth slice, mixed slice, and the 500³ perf shape
(depths 11..498). Verified on GB10 (sm_121), nvcc 13.0; sm_90 and sm_100
compile-verified.
