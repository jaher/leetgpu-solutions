# Fused Gate-Up Projection with SiLU — PyTorch (LeetGPU #146, hard)

Target: `python3 harness/test_phase2.py pytorch fused-gate-up-silu`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
g = xd @ Wd[:, :I]
u = xd @ Wd[:, I:]
output.copy_((g / (1.0 + torch.exp(-g)) * u).float())
```

fp64 GEMMs (the statement warns fp32/TF32/FP16 products exceed the
tolerance on larger tests — the torch default TF32 matmul would fail
here; .double() sidesteps it).

## Notes

- Statement example verified: [0.731059, 0], [0, 0.731059].
- Scaled case exercises SiLU saturation at gate ≈ ±20.
