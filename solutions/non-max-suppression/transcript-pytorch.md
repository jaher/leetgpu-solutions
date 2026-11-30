# Non-Maximum Suppression — PyTorch (LeetGPU #117, hard)

Target: `python3 harness/test_phase2.py pytorch non-max-suppression`
Result: **PASS, all 8 cases** (fp64 torch-verified spec).

## Implementation

Stable argsort of -scores gives the score-desc order with ties by
increasing index. Per kept box: a vectorized suppression sweep over
the remaining unsuppressed order (min/max/clamp IoU in fp64, strict >
threshold mask). keep.zero_() up front guarantees every entry is
written (1 via the walk, 0 for everything else).

## Bug found and fixed

- The first draft never wrote the 0 entries — case 7
  (iou_threshold=0) left a suppressed box at the -1 sentinel. The
  statement requires every entry written; zero-fill before the walk
  fixed it. (The same zero-fill discipline the Triton/Mojo versions
  needed for their device buffers — here it's the output semantic,
  not an uninitialized-memory issue.)

## Notes

- `order[oi].item()` syncs once per kept box; the suppression sweep
  itself is fully vectorized.
- Suppressed boxes re-checked against `~suppressed[later]` before the
  IoU (a suppressed box never suppresses).
