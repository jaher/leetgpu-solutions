# Transcript — 2D Subarray Sum (LeetGPU #48, medium)

Family solution — the kernel and design discussion are shared with
solutions/subarray-sum/transcript.md (#47/#48/#49 use one reduction design).
This problem's specific shape: N×M row-major, warp-per-row over columns
[S_COL..E_COL], rows [S_ROW..E_ROW]; 8 warps/block.

```
$ ./harness/test.sh 2d-subarray-sum
== 2d-subarray-sum
PASS
```

Cases: 3×3 sub-block, full 2×2, single element (1×2 array, cols [1..1]),
and the 10000² perf shape. Verified on GB10 (sm_121), nvcc 13.0; sm_90 and
sm_100 compile-verified.
