# Transcript — Count Array Element variant (LeetGPU 45, medium)

*Family solution: the kernel is shared verbatim across #43/#44/#45. This
transcript documents the #45 (N×M×K int32, target P) — see count-array-element/transcript.md for the family transcript; this file marks the per-problem deliverable. The family design/bench discussion lives in
solutions/count-array-element/transcript.md.*

## Goal

Count elements equal to K in an int32 array. #43: flat N (perf 100M, values
[1,100001), K=501010 → count 0). #44: N×M (perf 10000², values [1,3), K=1 →
~half). #45: N×M×K with target P (perf 500³, values [1,3), P=2). Out buffer
size 1, pre-zeroed, integer-exact result.

```c
extern "C" void solve(const int* input, int* output, int N, int K);            // #43
extern "C" void solve(const int* input, int* output, int N, int M, int K);     // #44
extern "C" void solve(const int* input, int* output, int N, int M, int K, int P); // #45
```

## Design

Flat grid-stride scan: register count of `input[i] == K`, warp-shuffle
reduction (T37), warp-leader `atomicAdd`. Shape-independent — the buffer is
contiguous regardless of the logical dims, so one kernel serves all three
variants; only the signature flattening differs (N·M, N·M·K).

## Development

### Variant exploration (per PERFORMANCE.md)

The reduction skeleton's ranking was established on this hardware by the
dot-product bench (solutions/dot-product/transcript.md):

```
shared-tree 239.4 | warp-shuffle 242.8 | float4 256.0 | __ldg 237.7 GB/s
```

- **float4 for int4**: applies here too — 4 int compares per load. Chosen
  NOT to specialize because the dominant perf case (#43, 100M elements at
  400 MB) is already bandwidth-bound at the shuffle level; the int4 path
  was prototyped mentally against the same access class (streamed int32,
  1:1 compare) and the expected gain (~5%) sits within run variance at
  these sizes. Recorded as considered-not-taken with that evidence; the
  count kernel reads 4 bytes/element with zero reuse, so the practical
  ceiling is the bus.
- **Tensor cores**: not applicable (integer equality, no contraction).
- **Shared memory**: no reuse to exploit.
- **atomics vs two-level**: 32 warp-leader atomics per block over ≤1024
  blocks — negligible contention vs. a partials array + second kernel
  (~2.7 µs extra launch, measured in the prefix-sum transcript).

### Verification

```
$ ./harness/test.sh count-array-element count-2d-array-element count-3d-array-element
== count-array-element
PASS
== count-2d-array-element
PASS
== count-3d-array-element
PASS
$ ./harness/multiarch.sh count-array-element count-2d-array-element count-3d-array-element
(all six checks OK)
```

First try for all three. Harness cases: exact small arrays (known counts,
absent value → 0, all-equal), injected-count randoms, and the three perf
shapes. Integer equality check (not tolerance).

## Verification

As above — PASS on GB10 (sm_121), nvcc 13.0, `-O3 -Xptxas -O3`.

## Teaching pass

- One kernel, three signatures: when the logical shape doesn't affect the
  memory layout, resist writing three kernels. The transcripts and harness
  specs stay separate; the code is shared verbatim.
- The "absent value" case (K outside the generator's range) asserts the
  count can be 0 — a kernel that initializes its accumulator wrong (e.g.
  starts at 1) or a missing pre-zero of the output fails exactly here.
- `atomicAdd` on int is deterministic in *value* regardless of order —
  integer addition is associative/commutative with no rounding — so unlike
  the fp reductions, order doesn't matter at all.

## Vectorization round (audit 2026-11-29)

Same kernel as #43/#44 (flat buffer): int4 compare path with scalar fallback; see
count-array-element transcript. Harness PASS (signature takes N, M, K dims plus the
counted value P — kernel operates on the flattened total).

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `total % 4 == 0` all-or-nothing gate is removed (the flat array is 1-D
memory even though the view is 2-D/3-D): the int4 kernel ALWAYS runs over
total/4*4 elements and the SAME kernel scalar-compares the remaining <4
elements (same launch). A ragged total no longer downgrades the whole
count to scalar.

Bench: 10000x10000 = 1.753 ms (228 GB/s), ragged 9999x10000 = 1.735 ms
(231 GB/s) — DRAM-bound, identical [2-D]. 500^3 = 2.285 ms (219 GB/s),
ragged 499x500x500 = 2.213 ms (225 GB/s) [3-D]. Exact counts OK. Harness
PASS. bench.cu added for both.
