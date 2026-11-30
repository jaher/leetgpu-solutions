# Non-Maximum Suppression — Mojo (LeetGPU #117, hard)

Target: `python3 harness/test_phase2.py mojo non-max-suppression`
(= `mojo solutions/non-max-suppression/non_max_suppression.mojo`,
self-checked against an fp64 host reference running the identical
sequential walk). Result: **PASS, 7/7 self-check cases** (statement,
N=1, equal scores, identical boxes, disjoint, threshold 0, clustered
N=64).

## Kernel layout

- `order_kernel` — thread per box: rank = count of boxes ordered
  before it (score desc, ties by index).
- `walk_kernel` — ONE thread runs the sequential walk: owner scan
  (first j with rank == r), keep + IoU sweep per survivor. O(N²)
  single-thread is fine for the self-check shapes and exactly matches
  the reference semantics.

## Bugs found and fixed

- **Device-buffer initialization (twice)**: `dkeep` and `dsup` were
  never zeroed on the device — Mojo device buffers are
  UNINITIALIZED. The N=1 case exposed it immediately (keep[0] read
  garbage 0-looking but the walk skipped the owner because sup[0]
  was garbage). Fix: copy zeroed host buffers to both before the
  kernels. This is the recurring "device buffers are uninitialized"
  lesson from sorting #15 (hist row zeroing) — now also for OUTPUT
  buffers, not just scratch.

## Mojo 1.2 conventions applied

- Int32/Int casts at compare sites (`rrank[j] == Int32(r)`,
  `rrank[k] > Int32(r)`).
- No `break` in device while loops — emulated with `j = n`.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
non-max-suppression --skip-cuda` →
`PASS non-max-suppression (triton:PASS pytorch:PASS mojo:PASS)`.
