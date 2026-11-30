# 2D Subarray Sum — Mojo transcript (LeetGPU #48)

**Spec**: sum input[S_ROW..E_ROW][S_COL..E_COL], int32 exact; perf
10000×10000.

## Kernel

`row_sum_kernel`: one block per window row (grid = nrows, block_dim =
256); lane i covers window columns sc+lane, sc+lane+256, ...; per-lane
Int64 slots at `block_idx.x·256 + lane` (the ROW OFFSET, not the
absolute row); Int64 host fold over all slots.

## Bugs hit (fixed in-session)

1. **Missing S_ROW**: the row index was `block_idx.x` without the +sr
   offset → sums of row 0.. only (got 0 vs want 12 on the 3×3 case).
2. **All-lanes-write-one-slot**: first fix wrote every lane's acc to
   `part[row]` — lane 255 (acc=0 for a 2-wide window) overwrote the
   real sums (got 0). Isolated with a no-while minimal kernel that also
   printed 0 while a const-write kernel printed correctly → the write
   race, not the loop. Fix: per-lane slots + host fold.
3. **Slot index OOB**: slots indexed by the ABSOLUTE row (sr + pid)
   while the buffer was sized nrows·256 — rows near the window end
   wrote past the buffer, corrupting neighbors (got 819 vs want 929 on
   the 512×512 case). Fix: index slots by block_idx.x.

## Result

```
case 3x3 rows[0,1] cols[1,2] got 12 ok
case 512x512 rows[10,500] cols[20,400] got 929 ok
case 10000x10000 rows[0,9998] cols[1,9999] got 599890166 ok
== 2d-subarray-sum: mojo PASS
PASS 2d-subarray-sum (cuda:PASS triton:PASS pytorch:PASS mojo:PASS)
```

Per-exercise suite: `bash tests/run_exercise.sh 2d-subarray-sum`.
