# Triton Transcript — Multi-Head Attention (LeetGPU #12, hard)

## Goal

Phase-2 Triton port of MHA: per head (contiguous column slice
[off, off+dk) of the row-major (N, dm) tensors, off = head·dk,
dk = dm/h): softmax(Q_i K_iᵀ/√dk)·V_i, heads concatenated in place.
fp32, fp64 reference, tol atol=rtol=1e-3. Shapes from the CUDA spec:
N=1 single-token, dk=2 scalar, dk=64 h=16, dk=32 h=8, dk=512 wide,
perf N=1024 dm=1024 h=16.

## Design

Flash-style online softmax, one program per (head, query-block) — a
per-head launch (h ≤ 64 launches): the kernel receives the head's
column offset as a scalar and indexes q/k/v/o at
row·dm + off + col. Keys stream in BN chunks; dk-length dots in
BK=32 chunks (ieee); the (BM, BD) accumulator covers the full dk
(BD = max(64, dk), BM=16/BN=32 for wide heads to bound registers —
dk=512 fits at BM=16). No masks beyond row/col bounds; heads are
fully independent.

## Development

### Attempt 1: passed first try

All 8 spec cases pass, including the statement example ([2.39, 2.89,
3.5, 4.0] row — hand-checkable), single-token (softmax over one key
= V row), dk=2 scalar path, and the dk=512 wide head. The GQA #80
flash structure carries over unchanged once the head offset is a
kernel argument.

## Result

PASS all 8 shapes. Files: solutions/multi-head-attention/triton.py.
Verified with harness/test_phase2.py triton multi-head-attention and
tests/run_exercise.sh multi-head-attention.
