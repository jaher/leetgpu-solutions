# Mojo Transcript — N-body Gravitational Force (LeetGPU #101, medium)

## Goal

Phase-2 Mojo port on the GB10 (Mojo 1.2.0, max.gpu driver path, no
atomics). Same semantics; fp64 accumulate per thread.

## Design

One THREAD per target body (grid (N,), block_dim=1): scalar fp64 loop
over all N sources — r-diff, d2·sqrt(d2) denominator, mass-weighted
accumulate, three fp32 stores. ε² = 1e-6 hardcoded as a Float64
literal (comptime-free). The fp64 host reference mirrors the kernel
serially; self-checks 8 shapes (5 handmade modes incl. coincident
bodies + the statement example, LCG random N=16/256/30) at 1e-4
(tighter than the harness 1e-2 — free with fp64). The perf size
N=8192 is O(N²) serial in the host reference (~67M fp64 interactions,
seconds) and stays validated in the CUDA/spec2 paths.

## Development

### Attempt 1: passed first try

The grouped-gemm (#99) lessons applied directly: no List/InlineArray
attempts — handmade cases fill inline via a mode switch in run_case,
random cases via the LCG; no host-buffer pointers cross function
boundaries (all fills happen inside run_case before device copies).
Kernel math is a straightforward scalar fold; the coincident-bodies
mode exercises ε-softening (every denominator (ε²)^{3/2}, all forces
zero).

## Result

PASS all 8 self-check shapes. Files:
solutions/n-body-force/n_body_force.mojo, mojo.py. Verified with
harness/test_phase2.py mojo n-body-force and
tests/run_exercise.sh n-body-force.
