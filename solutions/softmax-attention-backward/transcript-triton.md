# Triton Transcript — Softmax Attention Backward (LeetGPU #111)

## Goal

Phase-2 Triton port of softmax-attention backward: P =
softmax(QKᵀ·scale); dV = PᵀdO; dP = dO·Vᵀ; D_i = rowsum(dP⊙P);
dS = (dP − D)·P·scale; dQ = dS·K; dK = dSᵀ·Q. fp32, fp64 reference
(cross-validated against torch autograd at authoring time), tol
atol=rtol=1e-4. Cases up to 256×256×64.

## Design

Materialized-intermediate pipeline (7 small kernels): P (M×N fp32,
rowwise softmax via two score sweeps — max/sum then normalized store);
dP = dO·Vᵀ (gemm_nt); D = rowsum(dP·P) (one program per row, BN=1024
chunks); dS elementwise; then plain GEMM tiles — dQ = dS·K (gemm_nn),
dK = dSᵀ·Q and dV = Pᵀ·dO (gemm_tn: C = Aᵀ·B with grid axis 0 over
Kd-rows). The per-tile online-softmax alternative is WRONG for dV/dK:
softmax rows span the full N, so per-N-tile normalization multiplies
every P column by N/BN — materializing P (512 KB at 256×256) keeps
each kernel simple and exactly normalized.

## Development

### Attempt 1: per-tile softmax + sliced D — three structural bugs

The first draft fused everything into 3 kernels with per-tile softmax
(case 8's dV error 13.3: every N-tile normalized independently) and
the dq kernel's D computed over its 64-wide d-slice only (dQ error
4191: D_i is a per-ROW scalar over the full d). Restructured to the
materialized pipeline.

### Attempt 2: scale direction + missing dV launch + tn-grid axes

Three small bugs in the rewrite: the P kernel DIVIDED by the passed
scale (=1/√d) — double scaling (must MULTIPLY: sc·scale, since scale
is already 1/√d); the dV gemm was never launched; and both gemm_tn
grids were sized (d-tiles, N-tiles) while the kernel's rows are
Kd-tiles — transposed grids left dK/dV mostly unwritten (777
sentinels). Fixed all three; the intermediate-by-intermediate check
(P, dP, D each < 1e-5) localized the remaining faults instantly.

### Attempt 3: PASS (plus the #104 int64 spec trap again)

The handmade case tensors were built from all-int lists → int64 →
the kernel loaded garbage (same failure class as min-p #104);
.float() in the spec. All 9 spec cases pass.

## Result

PASS all 9 shapes. Files:
solutions/softmax-attention-backward/triton.py. Verified with
harness/test_phase2.py triton softmax-attention-backward and
tests/run_exercise.sh softmax-attention-backward.
