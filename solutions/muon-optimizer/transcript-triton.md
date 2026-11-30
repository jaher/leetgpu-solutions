# Muon Optimizer — Triton (LeetGPU #151, medium)

Target: `python3 harness/test_phase2.py triton muon-optimizer`
Result: **PASS, all 8 cases** (fp64 torch-verified spec,
`harness/specs2/muon-optimizer.py`).

## Design

The 5-step Newton–Schulz iteration as a kernel pipeline per step:

- `_prep_kernel` — V = momentum·Buf + G (flat).
- `_nuclear_kernel[(1,)]` — ||V||_F (single program, fp64).
- X0 = V/(||V||_F + 1e-7) via a host-side `mul_` (norm read back once).
- Per NS step: `_mm_kernel` A = X·Xᵀ (trans_b=1 — X stored (R, C) so
  the Gram reads X's rows twice), `_mm_kernel` A2 = A·A,
  `_ns_b_kernel` B = b·A + c·A2 (elementwise),
  `_mm_kernel` BX = B·X, `_ns_x_kernel` X = a·X + BX.
- Finalize: transpose back if the working orientation was (N, M),
  scale by √max(M, N) on the host.

The working orientation flips when M > N (spec-sanctioned) so the
Gram is (min(M,N), min(M,N)).

## Notes

- The first draft had leftover scaffolding (a shape-only dummy tensor
  and a dead conditional reshape) — cleaned before commit.
- fp64 GEMMs via `tl.dot` on fp64 tiles; the spec requires fp32+
  operands (no TF32/fp16) — fp64 gives margin.
- Statement example verified to 6 decimals.
