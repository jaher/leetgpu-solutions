# Mojo Transcript — Hadamard Transform (LeetGPU #103, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 butterflies, fp32 store.

## Design

One THREAD per row (grid (B,), block_dim=1): copy the row into the
output buffer, then scalar in-place butterfly stages h = 1..N/2 (pair
(blk+j, blk+j+h) → (a+b, a−b)) and a final /√N sweep. Rows fully
independent — no atomics, no shared state. The fp64 host reference
mirrors the algorithm serially. Self-checks 7 shapes (N=1 identity
rows, N=2, the statement rows, random N=16/32/256/1024) at 1e-5
(tighter than the harness 1e-4 — free with fp64). Perf size
B=8192/N=4096 validated in the CUDA/spec2 paths.

## Development

### Attempt 1: passed first try

The 2d-fft (#78) row-transform template (thread per row, scalar
in-place stages) maps directly; the XOR-partner insight wasn't even
needed at scalar granularity (explicit blk/j loops). All 7 shapes
passed on the first run.

## Result

PASS all 7 self-check shapes. Files:
solutions/hadamard-transform/hadamard_transform.mojo, mojo.py.
Verified with harness/test_phase2.py mojo hadamard-transform and
tests/run_exercise.sh hadamard-transform.
