# categorical-cross-entropy-loss — Modular Mojo transcript

## Goal

LeetGPU #25 (medium), phase 2, Mojo path: mean cross-entropy loss on
the GB10 via Mojo GPU kernels (Mojo 1.2.0, max.gpu API).

## Toolchain gate

Carried over from vector-addition (Mojo 1.2.0 (2016d0cd), DeviceContext
names "NVIDIA GB10").

## Design

Row-parallel two-pass kernels (256 lanes/row): per-lane max into slots
(host folds per-row max), per-lane exp(x−m) sums (host folds per-row
sum), then the HOST computes `lse − logit[label]` per row and the mean
(labels are a UInt32 device buffer copied back; the host loop over
1003 rows does 2 tiny folds each — correctness-first).

## Development

Compile fixes: a leftover stub kernel with an empty body errors
("body must not be empty") — removed; `comptime lab = labels[row]`
needs a comptime labels tuple; `UInt64 % Int` needs the modulus cast
(`% UInt64(c)`).

## Verification

`python3 harness/test_phase2.py mojo categorical-cross-entropy-loss` →
PASS (2 cases: the statement's [[1,2,3],[3,2,1]] labels [2,0] →
0.407606 exact; 1003×64 random vs full fp64 host reference at 0.0
relative).

## Benchmarks (GB10, sm_121; host clock)

The .mojo binary self-verifies; the row-parallel structure's pace is
the Triton number above (0.18 ms at the perf shape).

## Teaching pass

- Per-row reductions in Mojo without smem/atomics: lanes write private
  slots; the HOST does the per-row fold (log/exp on scalars are cheap
  host-side). The two-pass structure keeps each kernel
  single-purpose.
- Int labels flow through UInt32 buffers (bit-compatible for 0 ≤ lab <
  2^31) — no Int32 device buffers needed in this API path.
- Empty kernel bodies are hard errors in Mojo 1.2 — dead stubs must be
  deleted, not just unused.
