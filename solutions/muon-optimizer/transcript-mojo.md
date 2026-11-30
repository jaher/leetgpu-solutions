# Muon Optimizer — Mojo (LeetGPU #151, medium)

Target: `python3 harness/test_phase2.py mojo muon-optimizer`
(= `mojo solutions/muon-optimizer/muon_optimizer.mojo`, self-checked
against an fp64 host reference running the literal 5-step iteration
on (M, N)). Result: **PASS, 8/8 self-check cases** (statement
example, mom=0, square 4×4, tall 8×3, wide 3×8, 1×6, 6×1, 32×24).

## Kernel layout

- `prep_kernel` (V flat), `norm_kernel` (single-thread ‖V‖F),
  `scale_kernel` (X0 divide) — then per NS step:
- `gemm_kernel` ×3 (A = X·Xᵀ with trans_b=1; A2 = A·A; BX = B·X) +
  `ns_b_kernel` (B combine) + `ns_x_kernel` (X axpy).
- `finalize_kernel` — scale by √max(M, N), fp32 store.

The iteration runs on the (M, N) orientation directly (the
transposed variant is an allowed equivalence, not required); the
host reference matches.

## Mojo 1.2 conventions applied

- All kernel scalars Int32(...) at the enqueue; Float64 args
  (mom, sc) passed as Float64(...).
- The trans flag on gemm_kernel is an Int32 runtime arg (a comptime
  branch would need two kernels).
- Statement-example constants hardcoded for seed=0.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
muon-optimizer --skip-cuda` →
`PASS muon-optimizer (triton:PASS pytorch:PASS mojo:PASS)`.
