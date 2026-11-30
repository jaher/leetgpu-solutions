# Parallel Merge — Triton transcript (LeetGPU #71)

**Spec**: merge sorted A(M), B(N) into sorted C(M+N), exact, A-first
ties (the reference takes A when `ha[ia] <= hb[ib]`). Perf M=N=25M.

## Structure

Counting merge — three Triton kernels:

1. `_rank_a_kernel` — per A element: `rank = i + lower_bound(b, a[i])`
   (count of b strictly less; equal b's come after A on ties). Binary
   search unrolled 32 iterations per lane over the other array.
2. `_rank_b_kernel` — per B element: `rank = j + upper_bound(a, b[j])`
   (count of a ≤ b; equal a's come before B).
3. `_scatter_kernel` — writes `cat(A, B)` values to `c[rank]`.

The two bounds functions are exact duals: lower_bound for A, upper_bound
for B — together they interleave ties A-first exactly as the reference.

## Bug hit (fixed in-session)

The rank_b formula carried a drafting `m +` prefix (`rank = m + ib + lo`
and `rank_ptr + m + ib` for the STORE offset — the store offset is
correct, the rank was not): B's last element got rank m+n → out-of-range
scatter and an unwritten slot 0. Fix: `rank = ib + lo`. Case 1's dump
(ranks {1,3,2,4,6} vs the correct {1,3,0,2,4}) pinpointed it.

## Result

```
== parallel-merge: triton PASS         (all 5 spec cases)
PASS parallel-merge (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh parallel-merge`.
