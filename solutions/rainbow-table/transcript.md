# Transcript — Rainbow Table (LeetGPU #24, easy)

*Reconstructed from the session's harness output and git history (commit
2274ad6).*

## Goal

LeetGPU challenge 24: apply the 32-bit FNV-1a hash R times to each int32
element, writing the final uint32. Signature:

```c
extern "C" void solve(const int* input, unsigned int* output, int N, int R);
```

Exact match required (upstream atol=rtol=0). Input values in [0, 2^31]
(perf: N=5M, R=10). The hash (from the starter):

```c
hash = 2166136261;
for byte_pos in 0..3: hash = (hash ^ byte(input, byte_pos)) * 16777619;
```

with wraparound uint32 arithmetic.

## Design

One thread per element; loop R iterations of the 4-byte FNV round entirely in
`unsigned int` (defined wraparound in C for unsigned). The int→uint
conversion is a no-op bit-cast: `(unsigned int)input[i]` reinterprets the 32
bits, which is exactly what the reference's int64→uint32 view does.

The starter provides `__device__ fnv1a_hash(unsigned int)`; the solution
keeps it verbatim and adds the R-iteration loop — the challenge is testing
whether you notice the *hash of a hash* (the reference applies `fnv1a_hash`
R times, not a single hash of R bytes).

## Development

```
$ ./harness/test.sh rainbow-table
== rainbow-table
PASS
```

First try. The harness implements the reference hash on the CPU (uint32
wraparound, byte extraction by shifts), applies it R times, and requires
**exact** uint32 equality (compare_int, not compare_f) for (N,R) ∈
{(1,1), (4,3), (100,10), (255,1), (1024,5), (10000,20), (5000000,10)} with
inputs drawn uniformly from [0, 2^31].

## Verification

```
$ ./harness/test.sh rainbow-table
== rainbow-table
PASS
```

Toolchain: nvcc 13.0, `-arch=sm_121`, GB10.

## Teaching pass

- Unsigned overflow is the whole contract: `hash * 16777619` must wrap mod
  2^32. In signed int that's UB in C++; in `unsigned int` it's defined. The
  int32 input only feeds the initial bit-cast.
- The output dtype is uint32 while the input is int32 — a signature
  mismatch (using `int*` for output) compiles but fails exact comparison on
  any hash ≥ 2^31, which is ~half of all outputs. Type-checking the harness
  call is what catches it.
- Iterated hashing is trivially parallel (per-element independence) but
  serial within an element: R=10 rounds × 4 bytes = 40 dependent
  multiply-xor steps per thread.

## Vectorization round (audit 2026-11-29)

- **Before**: one element per thread, R sequential FNV rounds (dependent-multiply chain,
  ILP=1).
- **After**: uint4 path when `N % 4 == 0` and buffers aligned — 4 independent hash chains
  per thread (4x ILP on the dependent chain); scalar fallback.
- **Bench** (N=32M, R=1000, 10 iters): scalar **27.761 ms** → uint4 **26.765 ms** — **1.04x**.
  Small win: the kernel is ALU-bound on the multiply chain (1.04x ≈ the 4x-ILP / 4x-multiply
  tradeoff at ~equal issue width), not bandwidth-bound.
- **Checklist**: vectorized I/O ✓ (uint4, alignment-gated); ILP ✓ (4 independent chains);
  smem/shuffles/tensor cores n/a.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The all-or-nothing gate (`if (N % 4 == 0 && aligned)` → uint4, else the
ENTIRE array scalar) is replaced by bulk+tail: the uint4 path (4 independent
hash chains, 4x ILP on the dependent-multiply chain) ALWAYS runs over the
first N/4*4 elements when both buffers are 16B-aligned; a 1-launch 4-thread
tail kernel handles the remaining <4 elements. Ragged N no longer
downgrades the whole array to scalar.

Bench (perf shape N=5M R=10 and the ragged N=4,999,999): new bulk+tail
0.143 ms (279 GB/s) even-N; 0.112 ms (359 GB/s) ragged-N (compute-bound on
the hash chain, so the ragged shape runs faster than the perf shape's
noise band, not slower). Harness PASS on {1,4,100,255,1024,10000,5000000}
x R — exact match required, spot-worst err 0. bench.cu added.
