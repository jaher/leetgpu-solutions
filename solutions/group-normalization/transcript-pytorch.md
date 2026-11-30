# PyTorch Transcript — Group Normalization (LeetGPU #105)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): GroupNorm with G groups.

## Design

One call: TF.group_norm(X, G, weight=gamma, bias=beta, eps=eps) —
torch's native group norm matches the problem exactly (contiguous
channel groups, per-channel affine). Output via copy_. fp32 (no tf32
concern — normalization is not a matmul).

## Development

### Attempt 1: passed first try

All 10 spec cases pass; the fp64 spec reference itself was
cross-validated against F.group_norm at authoring time (bit-level
agreement), making this a tautology-safe solution — the spec and the
solve share the same battle-tested primitive.

## Result

PASS all 10 shapes. Files: solutions/group-normalization/pytorch.py.
Verified with harness/test_phase2.py pytorch group-normalization.
