# Muon Optimizer — PyTorch (LeetGPU #151, medium)

Target: `python3 harness/test_phase2.py pytorch muon-optimizer`
Result: **PASS, all 8 cases, first try** (fp64 torch-verified spec).

## Implementation

```python
V = momentum * Buf.double() + G.double()
X = V / (V.norm() + 1e-7)
a, b, c = 3.4445, -4.7750, 2.0315
Xt = X.t() if M > N else X
for _ in range(5):
    A = Xt @ Xt.t()
    B = b * A + c * (A @ A)
    Xt = a * Xt + B @ Xt
X = Xt.t() if M > N else Xt
output.copy_((X * math.sqrt(max(M, N))).float())
```

## Notes

- Exactly 5 steps; the iteration IS the specification (not the exact
  polar factor — square Gaussian inputs keep tiny singular values by
  design).
- The scale convention is √max(M, N) per this challenge (other Muon
  implementations differ — noted in the statement).
- G and Buf are read-only (the spec requires not modifying them);
  everything works on .double() copies.
