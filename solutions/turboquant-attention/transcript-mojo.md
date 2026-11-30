# TurboQuant KV Cache Attention — Mojo (LeetGPU #95, hard)

Target: `python3 harness/test_phase2.py mojo turboquant-attention`
(= `mojo solutions/turboquant-attention/turboquant_attention.mojo`,
self-checked against an fp64 host reference over the same inputs).
Result: **PASS, 6/6 self-check cases** (2x3x2x4 gz, 1x1x1x2, 2x3x4x4
gz, 8x64x64x16, 3x30x50x256, 16x256x128x16).

## Kernel layout (matches the verified formula)

- `qproj_kernel` ×2 — thread per (b, d) element, fp64 fold over k of
  Q[b,k]·Mat[k,d] into QP (= Q·Pi) and QS (= Q·S_mat). Launched twice
  with the same kernel code (Pi, S_mat).
- `score_kernel` — thread per (b, s) cell: fp64 fold over d of
  `cb[K_idx[s,d]]·QP[b,d] + scale·γ_s·signs[s,d]·QS[b,d]`, codebook
  gathered via the UInt8 K_idx. scale = √(π/2)/D passed as Float32.

## Encoder side (self-check only — not graded)

Host-side TurboQuant encoding of random K rows: nearest-centroid on
the codebook (evenly spaced [-1,1] over C entries), residual
r = K − cb[best], γ_s = ‖r‖, signs = sign(r·S_matᵀ) with 0 → +1.
The gamma_zero case (γ ≡ 0, signs ≡ 1) exercises the pure-MSE path
and doubles as a sign/gamma-independence check.

## Mojo 1.2 conventions applied from prior problems

- Pointer punning NOT needed here (no bitcast); plain typed pointers.
- All device scalars `Int32(...)` (bare Int not DevicePassable);
  loop indices `Int(...)`.
- UInt8 K_idx loads via `Int(ki.unsafe_offset(...)[])`; Int8 signs
  widen via `Float64(...)` on the Int8 value.
- `do_` name (not `do`) for the output buffer — reserved words keep
  biting (`out`, `pass`, `ref` are already on the list).
- Self-check tolerance 1e-3 + 1e-3·|want| (the reference chain is
  fp64; device fp64 fold matches well inside it).

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
turboquant-attention --skip-cuda` →
`PASS turboquant-attention (triton:PASS pytorch:PASS mojo:PASS)`.
