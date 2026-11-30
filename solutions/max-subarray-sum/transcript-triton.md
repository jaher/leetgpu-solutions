# Max Subarray Sum — Triton transcript (LeetGPU #51)

**Spec**: max sum of any contiguous window of EXACTLY W elements,
int32; reference is a sliding window; exact compare. Perf N=50000,
W=25000, values [−10,11).

## Structure

Prefix-sum route, all int64 (exact):

1. `cs = torch.cumsum(inp.long(), 0)` — device-wide int64 cumsum
   (exact; the subtraction route avoids a custom block scan).
2. `_winmax_kernel` — each program owns a 1024-wide slice of window-END
   positions i ∈ [W−1, n); loads `cs[i]` and `cs[i−W]` (masked, other=0
   so the first window subtracts nothing), computes `win = cs[i]−cs[i−W]`,
   folds a per-block int64 max into a maxes vector.
3. Host folds the ≤49 block maxes; `out.fill_`.

The window sums are exact (int64), and the reference's sliding-window
arithmetic is reproduced bit-for-bit — the compare is integer equality.

## Result

```
== max-subarray-sum: triton PASS       (all 7 spec cases)
PASS max-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh max-subarray-sum`.
