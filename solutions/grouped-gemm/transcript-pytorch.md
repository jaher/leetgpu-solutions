# PyTorch Transcript — Grouped GEMM (LeetGPU #99, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): per group,
C[s:e] = A[s:e] @ B[g]; empty groups skipped.

## Design

A host loop over G (≤ 64) groups with tensor slices: c[s:e] = a[s:e]
@ b[g]. Slicing on the leading axis keeps everything row-major; no
transposes (B is (K, N) per group — multiply directly). Empty groups
skipped with an e > s guard.

## Development

### Attempt 1: passed first try

All 10 spec cases pass, including the statement example ([[1,2,1],
[3,4,3],[11,11,6],[15,15,8]], verified when the spec was written).

## Result

PASS all 10 shapes. Files: solutions/grouped-gemm/pytorch.py.
Verified with harness/test_phase2.py pytorch grouped-gemm.
