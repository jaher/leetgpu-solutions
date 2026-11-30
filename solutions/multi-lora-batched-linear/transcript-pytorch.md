# Multi-LoRA Batched Linear — PyTorch (LeetGPU #133, medium)

Target: `python3 harness/test_phase2.py pytorch multi-lora-batched-linear`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec).

## Implementation

Base GEMM batched (`xd @ Wd`), then per adapter a: boolean mask over
adapter_ids, one grouped `(n_a, K) @ (K, R) @ (R, N)` chain, scatter
back with `yd[mask] += scale * z`. Tokens are ungrouped in the input
but grouped by the mask for the compute — the Punica/S-LoRA gather
pattern.

## Notes

- adapter −1 tokens never enter any group — base only.
- L ≤ 64 so the per-adapter Python loop is short; each iteration is
  fully vectorized over the group.
- Statement example verified.
