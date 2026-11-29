# Count 2D Array Element — Mojo transcript (LeetGPU #44)

**Spec**: count of input[i] == K; exact; perf 100M elements.

## Kernel

`lane_count_kernel`: nb = ceil(total/65536) blocks × 256 lanes; block
pid owns the chunk [pid·65536, min(pid·65536+65536, total)); lane i
starts at base+lane and strides 256 within the chunk, counting ==K
into its slot. Host folds all slots in Int64. Exact.

Self-check: the CUDA spec's fixed cases (values drawn to match each
case's domain), a random 512×512, and the full 10000×10000 perf shape
— all exact.

## Bugs hit (fixed in-session)

1. **Chunk-bound bug**: the first version looped `while i < total` from
   every block's base — block 0 covered the WHOLE array (87708 = full
   count), block 1 covered [65536, end) (3/4), etc.; the fold summed
   2.5× the true count at 512×512 and 763× at the perf shape. The
   per-block dump (block sums 87708/65783/43963/21921 = ×1, ×3/4, ×1/2,
   ×1/4) made the overlap obvious. Fix: clamp the loop end to the
   block's own chunk. Lesson: a "grid-stride" loop and a
   "block-chunked slots" reduction are DIFFERENT patterns — the
   former needs one block (or atomics), the latter needs chunk-clamped
   bounds.
2. `ref` is a reserved/unknown identifier in Mojo 1.2 (OLS #33 same
   finding) — renamed `want_cnt`.

## Result

```
case 2x2 K=2 got 1 want 1 ok
case 3x1 K=7 got 3 want 3 ok
case 1x5 K=1 got 3 want 3 ok
case 512x512 K=2 got 87708 want 87708 ok
case 10000x10000 K=1 got 49994043 want 49994043 ok
== count-2d-array-element: mojo PASS
PASS count-2d-array-element (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh count-2d-array-element`.
