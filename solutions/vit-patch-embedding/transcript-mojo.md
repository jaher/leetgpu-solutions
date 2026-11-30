# Vision Transformer Patch Embedding — Mojo (LeetGPU #118, medium)

Target: `python3 harness/test_phase2.py mojo vit-patch-embedding`
(= `mojo solutions/vit-patch-embedding/vit_patch_embedding.mojo`,
self-checked against an fp64 host reference over the same inputs).
Result: **PASS, 5/5 self-check cases** (statement example, 1x1x2x2
P=1 D=1, 2x2x1x1 single-pixel, 4x4x32x32 P=8, 2x3x16x16 D=256).

## Kernel layout

- `cls_kernel` — thread per (b, d): writes row 0 of every batch
  (cls + pos[0]). The first draft decoded b from a leftover
  `1024 * D` guard — same scaffolding bug as #115; fixed by passing
  the real B.
- `patch_kernel` — thread per (b, n, d), flat over B*N*D: fp64 fold
  over (C, P, P) with the image gather and the row-major weight
  index, + bias + pos[n+1]. Same 1024-decode bug fixed (N passed as
  N1 - 1 for the decode, output row n+1 for the store).

## Mojo 1.2 conventions applied

- Statement-example constants are hardcoded (comptime list iteration
  doesn't work — the kmeans #20 lesson).
- All device scalars `Int32(...)`; loop indices `Int(...)`.
- `pos` is a valid parameter name (only `out`/`ref`/`pass` bite).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
vit-patch-embedding --skip-cuda` →
`PASS vit-patch-embedding (triton:PASS pytorch:PASS mojo:PASS)`.
