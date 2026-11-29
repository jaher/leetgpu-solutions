# Monte Carlo Integration — Triton transcript (LeetGPU #35)

**Spec**: result = (b−a)·mean(y_samples); samples pre-drawn; tol
0.01 + 0.01·|ref|. Perf N=10M, y ∈ [−1000,1000), a=−10, b=10.

## Structure

`_partial_kernel`: BLOCK=1024 lanes per program sum their chunk with
`tl.sum` into one fp32 partial per block (nb ≈ 9766 at the perf
shape). The partial fold happens **on the host in fp64**
(`part.double().sum()`), and the final `(b−a)·S/N` scale-and-store is
a `result.fill_` — one scalar, no kernel needed.

## Bug hit (fixed in-session)

The first version folded the partials with a second single-block
Triton kernel at BLOCK=1024 — but nb ≈ 9766 partials, so only the
first 1024 were ever summed (the perf case returned 0.297 vs the true
−0.709). This is exactly the "second-level reduce block sized to the
PARTIAL COUNT" rule from softmax #5; here the cleaner fix is to skip
the second kernel entirely and fold on the host (fp64, deterministic,
nb ≤ ~10k elements is microseconds).

## Result

```
== monte-carlo-integration: triton PASS (all 4 spec cases)
PASS monte-carlo-integration (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh monte-carlo-integration`.
