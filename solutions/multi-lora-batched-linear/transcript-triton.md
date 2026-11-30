# Multi-LoRA Batched Linear — Triton (LeetGPU #133, medium)

Target: `python3 harness/test_phase2.py triton
multi-lora-batched-linear`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec,
`harness/specs2/multi-lora-batched-linear.py`).

## Design

- `_base_kernel` — (BT=16, BN=64) tile GEMM y = x@W with 64-wide
  K-chunks, fp64 accumulate via `tl.dot` on fp64 blocks.
- `_lora_kernel` — one program per (t, n-chunk of 64): reads
  adapter_ids[t]; for a ≥ 0 accumulates
  `Σ_r B[a,r,n]·xA[r]` with `xA[r] = Σ_k x[t,k]·A[a,k,r]` (R ≤ 64
  lanes, K-chunks of 64), adds scale·z into the y rows already
  holding the base term. a = -1 skips entirely.

## Notes

- `tl.dot` on fp64 tiles works on this Triton (3.8.0) — no
  input_precision needed for non-tensor-core fp64.
- The LoRA kernel is a read-modify-write on y AFTER the base kernel
  completes (launch ordering guarantees visibility).
- Statement example verified: [1.5, 2.5], [5.0, 2.0], [1.0, 1.0]
  (token 2 has adapter −1 → base only).
