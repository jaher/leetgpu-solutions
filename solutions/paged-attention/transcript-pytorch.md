# PyTorch Transcript — Paged KV-Cache Attention (LeetGPU #86, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): per sequence, gather the
context's K/V via the block table and compute softmax(Q·Kᵀ/√D)·V per
head over ALL positions.

## Design

Per-sequence loop (batch ≤ 32, negligible): index the physical blocks
with `block_table[s, :nb].long()`, gather with fancy indexing
`k_cache[idx]` (shape (nb, B, H, D)), flatten to (nb·B, H, D) and slice
to L for ragged contexts, then einsum scores 'hd,lhd->hl', softmax,
einsum output 'hl,lhd->hd'. The .float() casts are no-ops (inputs are
fp32) but keep the solve dtype-explicit. Output row written per
sequence.

## Development

### Attempt 1: passed first try

All 7 spec cases pass, including the statement's hand-checked example
([1, 2, 0, 0] via physical block 1 while physical block 0 holds
decoy data). The gather-reshape-slice pattern exactly mirrors the
spec2 fp64 reference, so correctness was verified by construction.

## Result

PASS all 7 shapes. Files: solutions/paged-attention/pytorch.py.
Verified with harness/test_phase2.py pytorch paged-attention.
