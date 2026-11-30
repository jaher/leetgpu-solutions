# Mojo Transcript — Parallel Reverse Scan / GAE (LeetGPU #110)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 carry.

## Design

One THREAD per batch row (grid (B,), block_dim=1): scalar reverse
carry loop with gamma/c passed as separate Float64 kernel arguments
(the Triton gamma-vs-c bug not repeated). The fp64 host reference
mirrors the loop serially. Self-checks 6 shapes (S=1, the statement
example, gamma=0, S=100, S=257 partial chunk, S=1024) against the
reference at 1e-5 — tighter than the harness 1e-3, free with fp64.
The perf shape (64×4096) is the same code path validated in the
CUDA/spec2 runs.

## Development

### Attempt 1: passed first try

The thread-per-row template (linear-recurrence #82 mojo, n-body
#101) maps directly onto a per-row reverse recurrence. Writing gamma
and c as separate parameters from day one avoided the delta/carry
constant confusion that cost the Triton path a debugging cycle.

## Result

PASS all 6 self-check shapes. Files:
solutions/gae-reverse-scan/gae_reverse_scan.mojo, mojo.py. Verified
with harness/test_phase2.py mojo gae-reverse-scan and
tests/run_exercise.sh gae-reverse-scan.
