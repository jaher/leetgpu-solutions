# Multi-Scale Deformable Attention — PyTorch (LeetGPU #123, hard)

Target: `python3 harness/test_phase2.py pytorch
multi-scale-deformable-attention`
Result: **PASS, all 5 cases** (fp64 torch-verified spec).

## Implementation

Per level, fully vectorized over (Q, H, P): x/y mapping, floor,
dx/dy; the 4 corners gathered via `vd[idx, hidx]` with clamped
indices and a boolean validity mask zeroing outside contributions;
weighted by `attn_weight[:, :, l, :]` exactly as given and
accumulated over corners and levels.

## Bug found and fixed

- `vd[idx]` with idx (Q, H, P) indexes only the FIRST dim of the
  (total, H, D) value tensor, yielding a 5-D (Q, H, P, H, D) — the
  head dim must be indexed too: `vd[idx, hidx]` with a broadcast
  arange(H). The broadcast error at the final copy_ exposed it.

## Notes

- Statement example verified.
