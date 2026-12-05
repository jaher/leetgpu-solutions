# sorting — transcript

## Goal

LeetGPU #15 (hard). Sort N ≤ 1M fp32 values ascending, IN-PLACE (result
written back to the input `data` array). Any algorithm permitted. Perf
shape N = 1,000,000.

## Design

The #36 radix-sort machinery applied to floats — the fastest house sorting
primitive, reused wholesale with one new idea:

1. **fp32 → uint32 order-preserving map** (the IEEE sign-magnitude trick):
   `x ≥ +0 → bits | 0x80000000` (raise the sign bit, so positives sort
   above every negative as unsigned); `x < 0 → ~bits` (flip all bits, so
   more-negative floats become smaller unsigned values). Inverse:
   `u ≥ 0x80000000 → u & 0x7FFFFFFF`, else `~u`. This gives a MONOTONE
   map — sorting the uint32s and mapping back yields the IEEE-ordered
   floats, including the −0.0 < +0.0 convention (−0 maps to 0x7FFFFFFF,
   +0 to 0x80000000).
2. Four 8-bit LSD passes of the #36 stable radix (hist per 1024-key chunk →
   single-block rank/base scan → match-any stable scatter), 64-bit indices
   this time (N up to 2³¹ territory for the elementwise kernels).
3. In-place: two scratch buffers (u, tmp) + transforms on the way in/out.

The stability of the underlying radix is unneeded for bare floats (equal
floats are identical bits... except −0/+0, which the map deliberately
distinguishes — and stability would preserve their input order, though the
total-order test accepts either). The reuse is about the proven geometry:
hist chunk = rank row = scatter block = 1024.

## Development with failures

None — the #36 debugging (stability, geometry, smem zeroing) was already
paid for; the only new code is the two transform kernels (~15 lines) and
64-bit index widening. The design notes:

- **`memcpy` for the bit reinterpretation**, not `__float_as_uint` — both
  work, but memcpy compiles to a register move and keeps the transform
  kernels compilable by host-side g++ for the reference (the spec uses the
  same f2u transform for its comparator).
- **Denormals sort correctly for free**: the bit map is total order over
  the entire fp32 encoding space, denormals included — the denormals
  harness case (1e-38 … 1e-45) pins it.

## Verification

- `harness/specs/sorting.cu`: statement example, −0/+0 zeros (IEEE total
  order), mixed-sign magnitudes (±1e30 … ±0.001), single element, sorted /
  reverse-sorted / all-equal 1024, random 100k, denormals, perf shape 1M —
  all PASS with exact float equality against std::sort under the same
  IEEE-order comparator.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at N = 1,000,000, best of 5:

| variant | time | throughput |
|---|---|---|
| transform + 4 radix passes + inverse | **1.236 ms** | 809 Mkeys/s |

vs the #36 uint32 radix at 50M keys (41.8 ms → 838 Mkeys/s): the same
rate at 1M — the pipeline is bandwidth-bound at every size tested, with
the transform passes adding ~25% to the key traffic (4 extra MB of reads
and writes) at no measurable rate cost. 809 Mkeys/s from CUDA-core radix
is inside family range; a bitonic variant would be ~3-4× slower at this
size (the hamming-top-k bitonic measured 54 ms at 250k keys with payloads).

## Teaching pass

- **The IEEE float→uint bit map is the standard bridge between float data
  and integer-sort machinery.** Sign-flip-for-positives /
  flip-everything-for-negatives turns the sign-magnitude float encoding
  into a two's-complement-style total order. Memorize it: it works for
  fp16/bf16/fp32 identically (adjusting widths) and is the reason radix
  sort generalizes to floats at all.
- **Reusing debugged machinery beats rewriting.** The #36 kernels transferred
  with only index-width changes; the four bugs paid for there (stability,
  geometry, smem zeroing, base double-count) would each have cost a debug
  cycle to rediscover. The corollary: when solving a new problem, scan the
  solution set for the closest primitive FIRST.
- **In-place APIs still get scratch space** — the "in-place" constraint is
  about the observable output location, not the working set; the transform
  in / radix ping-pong / transform out pipeline touches the input buffer
  exactly twice.
- **64-bit index widening is a mechanical but easy-to-miss port step** —
  N = 1M fits int32, but the elementwise grid math `(N+255)/256` and the
  chunk-base products approach 2³¹ only at the constraint ceiling; widening
  now avoids a future ceiling bug.

## Efficiency sweep round 9 (2026-12-05)

Baseline re-measure: **1.224 ms** (bench.cu at the perf shape; 816.8
Mkeys/s). Pathology: four per-call `cudaMalloc`/`cudaFree` pairs — two
of them 400 MB (u, tmp ping-pong buffers). Large-buffer alloc/free
synchronizes and dominated. Fixed with the cached-workspace pattern
(static pairs grown on demand). Re-bench: **0.451 ms (2.7x, 2218
Mkeys/s)**. CUDA harness bar PASS.
