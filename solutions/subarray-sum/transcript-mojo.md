# Subarray Sum — Mojo transcript (LeetGPU #47)

**Spec**: output[0] = sum input[S..E] inclusive, int32 exact; perf
N=100M.

## Kernel

`lane_sum_kernel` — the #44/#45 chunk-clamped scheme over the window
[block base = s + pid·65536, min(base+65536, e+1)); 256 lanes stride
the chunk, per-lane int32 slots, Int64 host fold. The runtime window
offsets (S, E as Int32 args) need no comptime trickery — the chunk
math runs in Int.

Self-check: a hand-set [1..5]/[1,3] = 9 case, a random 1M window, and
the full 100M perf shape (range sum 592497684 — exact).

## Result

```
case [1,3] of [1..5] got 9 ok
case len=1000000 [1000,999000] ok
case len=100000000 [17651,98765431] got 592497684 ok
== subarray-sum: mojo PASS
PASS subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh subarray-sum`.
