# vector-addition — Triton transcript

## Goal

LeetGPU #1 (easy), phase 2: C = A + B elementwise on the GB10 (sm_121),
N up to 100M (perf shape 25M). Same I/O contract as the CUDA solve:
`solve(a, b, c, n)` fills the pre-allocated `c`.

## Toolchain gate

- torch 2.14.1+cu130, triton 3.8.0 (pip, aarch64 wheel), CUDA 13.0 runtime;
  `torch.cuda.get_device_capability(0)` = (12, 1) — sm_121 supported by the
  pip wheel's PTX target list without a source build.
- Gate test: a BLOCK=256 add kernel over 4096 elements, max err 2.4e-07 ✓.
- Environment: no root/ensurepip on the container Python → uv-managed
  CPython 3.11.18 at /tmp/p2env (the uv python ships Python.h, which the
  pip triton wheel's JIT needs to compile its CUDA driver shim; the system
  python lacks the headers and triton's driver.c fails to build there).
  numpy 2.4.6 added for torch interop.

## Design

1D grid of BLOCK=1024-thread programs, one per 1024-element chunk, masked
tail (`offs < n`) — the standard Triton elementwise pattern. BLOCK=1024
gives each program a 4KB×3 working set; the launch is memory-bound at
N=25M (300 MB moved), so nothing else matters.

## Development

First run of the gate test failed with `@jit functions should be defined
in a Python file` (a `-c` string can't host @triton.jit) — moved to real
files. Second failure: triton's driver shim failed to compile under the
system python (`Python.h: No such file or directory`) — solved with the
uv python (headers included). Third: the harness loader initially inserted
`solutions/vector-addition` into sys.path, shadowing the triton package
with our triton.py (`No module named 'triton.language'`) — removed the
path insert; solution files are loaded by importlib path, never via
sys.path.

## Verification

`python3 harness/test_phase2.py triton vector-addition` → PASS (5 cases:
n=1, 3, 1023, 4096, 25M; exact equality against torch.add on device).

## Benchmarks (GB10, sm_121; N=25M, 20-run mean after 3 warmups)

| variant | time | effective bandwidth |
|---|---|---|
| triton BLOCK=1024 | 1.296 ms | 231 GB/s |
| pytorch torch.add | 1.283 ms | 234 GB/s |
| CUDA v1 scalar (phase-1) | 1.2913 ms | 232 GB/s |

All three sit at the 232 GB/s DRAM streaming peak — this kernel is pure
bandwidth and every implementation saturates it.

## Teaching pass

- Triton's masked tail (`mask=offs < n`) replaces the CUDA guard `if
  (i < n)` — same contract, and the mask applies to BOTH load and store.
- `tl.load`/`tl.store` with masked pointers is the whole kernel; the
  grid math `ceildiv(n, BLOCK)` is the only shape-sensitive line.
- The pip triton wheel needs Python dev headers at runtime (its JIT
  compiles a small driver.c); a headered python is a hard dependency —
  this is the phase-2 environment's main gotcha.
