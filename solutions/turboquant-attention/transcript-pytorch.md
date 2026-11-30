# TurboQuant KV Cache Attention — PyTorch (LeetGPU #95, hard)

Target: `python3 harness/test_phase2.py pytorch turboquant-attention`
Result: **PASS, all 7 cases** (fp64 torch-verified spec).

## Implementation

Direct tensor form of the harness cell formula (key side unrotated):

    QP = Q.double() @ Pi.double()          # (B, D)
    QS = Q.double() @ S_mat.double()       # (B, D)
    cb = codebook.double()[K_idx.long()]   # (S, D) gather
    MSE = (cb[None] * QP[:, None]).sum(2)  # (B, S)
    RES = (signs[None] * QS[:, None]).sum(2)
    out = MSE + (√(π/2)/D)·γ[None] * RES

`scores.copy_(...)` writes the fp32 result into the provided out
buffer (the harness NaN-prefills it; copy_ keeps the harness check on
full coverage).

## Notes

- `K_idx.long()` before indexing — IntTensors index as int64 only.
- A leftover dead `if False else` from an earlier draft (pairing the
  residual with QP) was removed before commit; the committed file is
  the clean two-line MSE/RES form.
- Same 7 cases as triton.py and the spec: statement example (Pi=S_mat=I,
  gamma=0, hand-checked values), 1x1-D1, gamma=0, 8x64x64x16,
  D50-C256, 16x128x256x16, 16x1024x128x16.
