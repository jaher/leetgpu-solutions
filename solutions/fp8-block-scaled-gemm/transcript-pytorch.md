# FP8 Block-Scaled GEMM — PyTorch (LeetGPU #140, hard)

Target: `python3 harness/test_phase2.py pytorch fp8-block-scaled-gemm`
Result: **PASS, all 5 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
xd = x_q.float().double()                     # native e4m3 decode
xs_full = x_scales.double().repeat_interleave(128, dim=1)
y.copy_(((xd * xs_full) @ (wd * ws_full).t())).half()
```

## Notes

- torch's float8_e4m3fn → fp32 conversion IS the decode — no manual
  bit math needed.
- `repeat_interleave(128, dim=1)` broadcasts the per-block scales to
  per-element.
- Statement example verified: [256, −128], [128, −64].
