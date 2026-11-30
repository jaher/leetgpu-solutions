# Transcript — multi-head-cross-attention (PyTorch, GB10)

**Problem (#26, hard):** non-causal SDPA, same contract.

## Design

Per head, fp64: slice `Qd[:, h, :]`, `Kd[:, h, :]`, `Vd[:, h, :]`
from the (pos, head, dim) tensors, compute
`softmax(Qh @ Kh.t() * scale, dim=-1) @ Vh`, write into
`out[:, h, :]`. Downcast once at the end into the output buffer.

M ≠ N is native here (matmul shapes (M,D)@(D,N)); no mask is the
natural case. fp64 matches the reference arithmetic; the softmax
normalizes over the full N keys.

First try — no bugs. The (pos, head, dim) layout makes per-head
slicing trivial compared to the packed (B, H, L, D) convention of
the #12 self-attention problem.

## Verification

```
$ P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh multi-head-cross-attention --skip-cuda
PASS multi-head-cross-attention (triton:PASS pytorch:PASS mojo:PASS )
```
