# PyTorch Transcript — Hadamard Transform (LeetGPU #103, medium)

## Goal

Phase-2 pure-PyTorch port (no custom CUDA): log2(N) vectorized
butterfly stages per row, no data-dependent indexing beyond gathers.

## Design

Stage h operates on the whole batch at once: partner index j2 = idx ^
h (a precomputed arange XOR h), a = y[:, idx], b = y[:, j2] (fancy
indexing = gather), and the update new[j] = a + b if bit h of j is 0
else b − a via torch.where — consistent for both members of each pair
because the XOR partner is symmetric. After log2(N) stages,
output.copy_(y / sqrt(N)).

The sign convention check: for the right element j (bit set), the
butterfly writes y[j] = y[j^h] − y[j]; expressing both sides through
the same gather formula (a = old[j], b = old[j^h]) avoids any scatter
(race-free by construction).

## Development

### Attempt 1: passed first try

All 12 spec cases pass, plus a dense-Hadamard cross-check at N=8
(direct H@x/√N vs the butterfly — bit-exact agreement in fp64).

## Result

PASS all 12 shapes. Files: solutions/hadamard-transform/pytorch.py.
Verified with harness/test_phase2.py pytorch hadamard-transform.
