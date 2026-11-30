# Transcript — sliding-window-attn (PyTorch, GB10)

**Problem (#59, hard):** sliding-window SDPA, same contract.

## Design

Per-row loop over clamped windows: slice `Kd[lo:hi+1]`,
`(Kh @ Qd[m]) * scale`, `torch.softmax`, `P @ Vd[lo:hi+1]` — all
fp64, written into a preallocated (M, d) fp64 plane, downcast once
at the end. Windows are ≤ 65 keys so the M-row loop is trivially
cheap (M × 65 × d work vs the M² full-attention matrix), and the
clamped slicing handles both edge asymmetry and w > M natively.

First try — no bugs.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh sliding-window-attn --skip-cuda
PASS sliding-window-attn (triton:PASS pytorch:PASS mojo:PASS )
```
