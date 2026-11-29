# rainbow-table — Triton transcript

## Goal

LeetGPU #24 (easy), phase 2, Triton path: apply the FNV-1a hash (4
byte-lane rounds over the 32-bit value, truncated to 32 bits) R times to
each int32 element; output the bit pattern as uint32. Exact compare.
Perf shape N=5M, R=10.

## Toolchain gate

Carried over from vector-addition (torch 2.14.1+cu130, triton 3.8.0,
uv CPython 3.11.18 at /tmp/p2env, capability (12,1)).

## Design

One thread per element; each of the R rounds restarts the hash at the
offset basis and folds the 4 bytes of the CURRENT value (not the
accumulator!) through `(h ^ byte) * PRIME mod 2^32`. All arithmetic in
uint32 — Triton's uint32 mul wraps naturally, matching the reference's
`& 0xFFFFFFFF` masking. `tl.static_range(4)` unrolls the byte loop; R is
a runtime arg (up to 50 in tests).

## Development

Two failures, both instructive:
1. **Constexpr globals need instantiation**: `FNV_PRIME: tl.constexpr =
   16777619` at module scope is NOT visible inside @jit (NameError:
   cannot access global variable) — the annotation form isn't
   supported; `FNV_PRIME = tl.constexpr(16777619)` is.
2. **Accumulator/value confusion**: the first kernel reset the hash to
   the basis and never re-read the input — every element converged to
   hash(0) (all three outputs identical). The FNV fold consumes the
   *current* value's bytes while h accumulates; separating `cur` (value
   flowing between rounds) from `h` (per-round accumulator) fixed it.

## Verification

`python3 harness/test_phase2.py triton rainbow-table` → PASS (8 cases:
R=1..50, values 0..2^31-1, N=1..5M, exact equality vs the reference's
int64-masked implementation).

## Benchmarks (GB10, sm_121; N=5M, R=10, 20-run mean)

| variant | time | effective bandwidth |
|---|---|---|
| mojo 256 | 0.169 ms | 237 GB/s |
| triton BLOCK=1024 | 0.182 ms | 220 GB/s |
| pytorch (eager int64 chain) | 84.7 ms | 0.5 GB/s |
| CUDA uint4 (phase-1, R=1000) | — | ~120 GB/s equiv (26.8 ms at 32M) |

The hash is compute-light (40 int ops per round) — at R=10 the kernel is
still bandwidth-bound reading the 20 MB input once and writing the
output.

## Teaching pass

- Triton globals in kernels must be `tl.constexpr(value)` instances,
  not annotated aliases — the error message names the distinction.
- In iterated-hash kernels the accumulator and the hashed value are
  different variables; conflating them turns every element into
  hash-of-zero (a silent-wrongness bug the exact compare catches
  immediately).
- uint32 wraparound is free in Triton/Mojo but the torch reference pays
  int64 promotion + masking per op — 400× slower at this shape.
