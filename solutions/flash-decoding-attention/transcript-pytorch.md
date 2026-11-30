# Flash Decoding Attention — PyTorch (LeetGPU #141, hard)

Target: `python3 harness/test_phase2.py pytorch flash-decoding-attention`
Result: **PASS, all 6 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
sc = einsum("thd,shd->ths", Qd, Kd) / sqrt(D)
w = softmax(sc, dim=2)                 # S is dim 2 (T, H, S)!
output = einsum("ths,shd->thd", w, Vd)
```

## Notes

- The (T, H, S) layout puts S on dim 2 — softmax(dim=1) silently
  normalizes over H (=1) giving garbage; the statement example caught
  it before the spec shipped.
- Statement example verified: [3, 4], [3.4067, 4.4067].
