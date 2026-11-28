# Harness

Local test harness for the solutions, running on the GB10 (sm_121, CUDA 13.0).

## Design

Each solution lives in `solutions/<slug>/solution.cu` and must define
`extern "C" void solve(...)` matching the LeetGPU signature for that problem
(see the problem's `spec.cuh`).

For each problem the harness compiles three translation units:

- `solutions/<slug>/solution.cu` — the candidate (defines `solve`).
- `harness/specs/<slug>.cu` — problem spec: input generation, reference
  implementation (defines `ref_solve`), output comparison, tolerance.
- `harness/main.cu` — generic driver: allocates buffers, fills inputs, runs
  `solve`, runs `ref_solve` on fresh copies of the inputs (so in-place
  mutation by the candidate can't corrupt the reference), compares outputs
  with `atol`/`rtol`, prints PASS/FAIL.

Everything is wired through a per-problem `Spec` struct defined in
`harness/spec.h`. The spec file for each problem declares its tensors and
kernels; the driver is shared.

## Usage

    ./harness/test.sh <slug>            # build + run one problem
    ./harness/test.sh <slug> <slug> ... # several
    ./harness/test.sh all               # everything in specs/

A solution counts as done only when this prints PASS on the GB10.

## Performance benchmarking

    ./harness/perf.sh <slug>

Runs `solutions/<slug>/bench.cu` when present (variant timing on the GB10,
per PERFORMANCE.md). Solutions record the per-variant numbers in their
transcript.md.
