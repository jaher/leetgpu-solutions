# Mojo Transcript — Linear Recurrence (LeetGPU #82, medium)

## Goal

Phase-2 Mojo port of the SSM scan primitive on the GB10 (Mojo 1.2.0,
max.gpu driver path). Same semantics, fp32 in/out, fp64 accumulate.

## Design

One THREAD per batch row (grid_dim=B, block_dim=1): scalar sequential
carry h[t] = a[t]·h[t−1] + x[t] in fp64 over the row, fp32 store per
element. No atomics, no inter-thread communication, no chunking — at
B ≤ 256 rows the GPU is idle-parallel enough, and L=16384 sequential
fp64 FMAs per thread is microseconds. Self-checks 7 shapes (including
a=0 ⇒ h=x, a=1 ⇒ cumsum, and the 64×16384 perf shape) against an fp64
host reference at the CUDA-harness tolerance 1e-5+1e-5·|want| (tighter
than the spec2 1e-3 bar — the fp64 carry makes it free).

## Development

### Attempt 1: passed first try

The thread-per-row pattern (established in 2d-fft #78 rows/cols) fits
a per-row recurrence perfectly. The self-check even validates the perf
shape exactly (the CUDA harness reduces it for CPU-reference cost; the
Mojo fp64 host reference does 1M sequential folds in ~seconds).

## Result

PASS all 7 self-check shapes. Files:
solutions/linear-recurrence/linear_recurrence.mojo, mojo.py. Verified
with harness/test_phase2.py mojo linear-recurrence and
tests/run_exercise.sh linear-recurrence.
