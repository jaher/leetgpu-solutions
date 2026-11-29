# multi-scale-deformable-attention — transcript

## Goal

LeetGPU #123 (hard). Deformable-DETR core: per (query, head, level,
point), un-normalize (loc_x, loc_y) into the level's pixel grid
(x = loc_x·W−0.5, half-pixel convention), bilinear-sample with ZERO
padding outside the grid (locations are NOT clamped, range
[−0.25, 1.25]), weight by attn_weight as given (may be unnormalized,
range [−5, 5]), accumulate over levels × points. The pyramid is one
flat `value` tensor with level offsets = exclusive prefix sum of
H_l·W_l. Perf shape: every pyramid pixel is a query — Q=21760, H=8,
d=32, L=4, P=4, shapes [(128,128),(64,64),(32,32),(16,16)].

## Design

One warp per (query, head) — grid (Q, H) of 32-thread blocks:

- Level starts/sizes in registers (L ≤ 8, computed by every lane —
  trivial).
- Per (l, p): lane 0 computes (x0, y0, dx, dy) — actually every lane
  computes the same (redundant but free); the four bilinear corners
  are enumerated with an unrolled loop; out-of-range corners skip.
- Feature gather: lane-strided `c = j·32 + lane` over d ≤ 64 — for a
  fixed corner, the c-strided reads of `value[...·H + h)·d + c]` are
  contiguous ✓. Corner weights (dy/dx products) folded with
  attn_weight.
- Output: 2 register slots per lane, one write.

## Development with failures

None — all 11 spec cases passed on the first run. The half-pixel
convention (x = loc·W − 0.5, floor, dx = fractional part), the
zero-padding rule (skip out-of-range corners, don't clamp), and the
flat level-offset indexing were transcribed directly from the
statement's formulas; the example's hand-checked values ([6.25],
[3.25] — including the dx=dy=0 phantom-corner case and the
only-one-corner-inside case) pinned the boundary semantics before any
kernel was written.

## Verification

- `harness/specs/multi-scale-deformable-attention.cu`: statement
  example (hand-checked [6.25, 3.25]), 1×1 level minimum, non-square
  level (2×3), two levels, zero value, out-of-range locations
  ([-0.1, 1.1]) with unnormalized weights, three levels, 8 points at
  d=64, odd dims (15×7 level, loc [-0.2, 1.2]), ragged levels
  (13×11/7×5/3×3/2×1, 5 points), perf shape (every pyramid pixel) —
  full (q, h) sweeps ≤ 300 queries, 300 sampled for the perf shape,
  against a CPU double reference recomputing the full bilinear path.
  Tolerance 1e-4 + 1e-4 rel (platform atol/rtol). All 11 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at Q=21760, H=8, d=32, L=4, P=4, best of 5:

| variant | time | gather bandwidth |
|---|---|---|
| warp per (query, head) | **2.06 ms** | ~692 GB/s corner-gather |

The gather traffic bound (Q·H·L·P·4 corners·d floats = 1.43 GB if all
corners hit) is mostly L2-served: the pyramid's rows are hot across
the queries that sample them (every pixel IS a query here), and
out-of-range corners skip entirely. 2.06 ms puts the effective L2
bandwidth near 700 GB/s — the kernel is gather-bound as expected for
deformable attention, and the warp-per-(q,h) shape with contiguous
feature gathers is the right granularity.

## Teaching pass

- **Zero padding ≠ clamping.** `grid_sample(align_corners=False)`
  semantics: out-of-range corners contribute ZERO weight, not the
  nearest pixel. The statement's example exercises both paths (dx=dy=0
  phantom corners get zero weight; a location outside the grid keeps
  only its in-grid corner). Clamping would pass many random tests and
  fail exactly these.
- **The half-pixel convention centers pixel (r, c) at (c+0.5)/W** —
  hence the −0.5 after un-normalizing. Getting this wrong flips which
  pixels a location 0.5 lands between; the hand-checked example pins
  it.
- **Flat pyramid indexing is one formula**: value row = level_start[l]
  + r·W_l + c_pix, then the (row, head, dim) stride chain. Level
  offsets in registers (L ≤ 8) — no HBM round trip, no prefix-sum
  kernel.
- **Warp-per-(query, head) with lane-partitioned features** is the
  natural shape when d ≤ 64 and the per-query work (L·P·4 corner
  gathers of d-wide vectors) is small but irregular — every lane's
  gather is contiguous, no smem needed, no cross-warp coordination.
