# Segmented Exclusive Prefix Sum — Mojo transcript (LeetGPU #70)

**Spec**: out[i] = exclusive prefix within i's segment; tol 1e-3.

## Kernels

- `scan_kernel` — one block per chunk; thread 0 walks the chunk
  serially in fp64: exclusive-with-reset scan into `o`, per-element
  `rst[i]` (has a reset occurred at or before i in this block), block
  total `btot` (run after the last element = run since the block's last
  reset), flag-at-block-start `bflag`, and any-flag-in-block `bany`.
- Host fold — `offset[b+1] = flag@(b+1)start ? 0 : (bany[b] ? btot[b] :
  offset[b] + btot[b])`: when a segment restart happened inside block
  b, the carry into b+1 is just the run since that restart (the old
  chain added the stale pre-reset carry — elements 512..517 were off by
  exactly the pre-reset run).
- `add_off_kernel` — adds the block offset only where `rst[i] == 0`,
  CHUNK-CLAMPED (the first version grid-strided to the array end, so
  every block re-added its offset across later chunks — 0.7525 = off[1]
  leaking into element 512 diagnosed it).

Self-check: the CUDA spec's five non-perf cases — the n=1000/seg=7
case (mid-block resets + misaligned block boundaries) exercises every
rule; all exact to 0.0.

## Result

```
case n=1 seg=1 ok (worst 0.0)
case n=4 seg=2 ok (worst 0.0)
case n=16 seg=4 ok (worst 0.0)
case n=1000 seg=7 ok (worst 0.0)
case n=1000 seg=256 ok (worst 0.0)
== segmented-prefix-sum: mojo PASS
PASS segmented-prefix-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh segmented-prefix-sum`.
