# 2D Max Pooling — Mojo transcript (LeetGPU #42)

**Spec**: NCHW max_pool2d; exact; perf 4×64×256×256 k=3 s=2 p=1.

## Kernel

`maxpool_kernel`: one thread per output element, 3-D grid
`(ceil(wo/16), ceil(ho/16), n·c)`; per-thread scan of the k×k window
with bounds guards (−1e30 start, strict `>` fold) — the direct
analogue of the phase-1 CUDA kernel. Out dims computed in-kernel from
h/w/k/s/p.

Self-check: `run_case[n, c, h, w, k, s, p]` comptime shapes over the
CUDA spec's four non-perf cases, each against the same host windowed
max — exact (integer-equal floats, zero mismatches).

## Result

```
case n=1 c=1 h=4 w=4 k=2 s=2 p=0 ok (bad 0)
case n=1 c=1 h=4 w=4 k=3 s=1 p=1 ok (bad 0)
case n=2 c=3 h=8 w=8 k=2 s=2 p=0 ok (bad 0)
case n=1 c=2 h=7 w=5 k=3 s=2 p=1 ok (bad 0)
== 2d-max-pooling: mojo PASS
PASS 2d-max-pooling (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-max-pooling`.
