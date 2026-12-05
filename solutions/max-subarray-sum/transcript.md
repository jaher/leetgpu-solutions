# Transcript — Max Subarray Sum (fixed window) (LeetGPU #51, medium)

## Goal

LeetGPU challenge 51: maximum sum of any contiguous window of EXACTLY
`window_size` elements, int32, exact result. Perf: N=50000, W=25000, values
in [−10, 11). The reference is a sequential sliding window. Signature:

```c
extern "C" void solve(const int* input, int* output, int N, int window_size);
```

## Design

Two phases on the GPU:

1. **Exclusive prefix sum** of input into `prefix` (two-level Blelloch, same
   structure as solutions/prefix-sum): `prefix[i] = sum input[0..i-1]`, plus
   a final `prefix[N] = total` slot. Window i sum = `prefix[i+W] − prefix[i]`.
2. **Max-reduction** over the N−W+1 window sums: grid-stride, warp-shuffle,
   warp-leader `atomicMax` on **unsigned ordered ints** (sign-flip mapping
   `v ^ 0x80000000` makes signed order = unsigned order, so negatives work).

The ordered-int mapping here differs from the float one: for ints, two's
complement bit order is already monotone within a sign, so flipping ONLY
the sign bit (not the float-style two-mask XOR) is the correct map. The
float mapping REVERSES the order of negative ints (−1 → 0, INT_MIN →
0x7fffffff) — a bug the all-negative-window harness case caught.

## Development

This problem took three bug-fix rounds, each caught by a harness case and
root-caused with standalone repros (`/tmp/msa*.cu`):

### Round 1: missing total slot

N=5 W=2 gave 7 instead of 9 — the last window (i=3) reads `prefix[5]` which
the scan never wrote (only N entries at prefix+1, indices 1..N−1... the
total-sum slot `prefix[N+1]` was missing). Fix: write the total into
`prefix[1+N]` from the scanned partials.

### Round 2: scan_small dropped the chunk totals

With the total slot added, N=4096-class cases still failed. Dumping the
partials through the phases (`/tmp/msa3..7.cu`):

```
partials after scan_chunk (prefix+1): 15 (want 15)
partials after scan_small: 0 (want 15)
```

The int `scan_small_kernel` wrote the **exclusive** scan
(`data[i] = temp[i]`), unlike the float version in prefix-sum which writes
inclusive (`+ a`). The chunk totals were being replaced by exclusive
prefixes (partials[0] → 0). Fix: `+ a` / `+ b` in scan_small's writes —
scan_small must be inclusive so `partials[chunks-1]` is the grand total and
`add_offsets` sees chunk-total prefixes.

### Round 3: two conflicting semantics — scan_chunk vs scan_small

After blanket-applying `+a` to both kernels, the prefix layout became
inclusive and the window formula `prefix[i+W]−prefix[i]` broke the other way
(got 5, want 4 on {5,−1,−1,−1,5}). The two kernels need DIFFERENT outputs:

- `scan_chunk` → **exclusive** (window formula contract), no `+a`.
- `scan_small` → **inclusive** (offsets = running chunk totals), with `+a`.

The dump confirmed each layout: `[0, 0,5,4,3,2]` (exclusive) vs
`[0, 5,4,3,2,7]` (inclusive). Reverted scan_chunk, kept scan_small inclusive.

### Round 4: the ordered-int mapping

All-negative windows ({−5,−3,−8}, W=2 → −8) returned INT_MIN: no window
"beat" the sentinel. Root cause: I reused the *float* ordered mapping
(`^ 0xffffffff` for negatives) on ints, which reverses negative order
(−1 → 0x00000000 < −8 → 0x00000007 < INT_MIN → 0x7fffffff). The correct
int map flips only the sign bit: `ordered(v) = (unsigned)v ^ 0x80000000`
(monotone: INT_MIN→0, −1→0x7fffffff, 0→0x80000000, INT_MAX→0xffffffff).
Fix in both the kernel and the host-side decode.

### Final verification

```
$ ./harness/test.sh max-subarray-sum
== max-subarray-sum
PASS
$ ./harness/multiarch.sh max-subarray-sum
== max-subarray-sum: sm_90 OK
== max-subarray-sum: sm_100 OK
```

Harness: {1..5} W=2, {5,−1,−1,−1,5} W=2 (all-negative interior), W=N,
all-negative windows, uniform W=N/2, and the perf shape (50000, 25000);
integer equality against a CPU sliding window.

## Variant exploration (per PERFORMANCE.md)

- **Sliding window via prefix sums** (chosen) vs. **parallel sliding window
  with per-window sums** (each thread sums W elements — O(N·W), dead on
  W=25000) vs. **segmented tree** (overkill for fixed W). The prefix-sum
  approach is O(N) work.
- The prefix machinery is reused from solutions/prefix-sum — the second
  consumer of that structure (the first was prefix-sum itself).
- Max-reduction: warp shuffles + unsigned `atomicMax` (the int overload
  would be wrong for negatives — hence the ordered mapping).
- Tensor cores / float4: not applicable (int32, data-dependent scan).

## Teaching pass

- **Adjacent scan semantics must be decided per consumer**: exclusive for
  the difference formula, inclusive for the offsets. Sharing one kernel
  with the wrong polarity produces answers that are wrong only for some
  windows — the {1..5} case (monotone input) masked round 3 partially.
- **The int ordered-int trick is `^ 0x80000000`, not the float two-mask
  version.** They look similar and the float version "works" for positive
  inputs — only an all-negative test case exposes it.
- Prefix-sum + difference is the general answer to fixed-window
  aggregations; the extra `prefix[N] = total` slot is what keeps the last
  window from reading garbage.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Prefix-sum + windowed max structure: the Blelloch scan stages (as prefix-sum) plus an
  atomicMax fold. int4 breaks the scan index math; the win would be negligible at the
  N=50000 perf size (launch-bound).
- **Checklist**: vectorized I/O — rejected (scan structure) ✓; smem scan ✓; atomicMax on
  ordered ints ✓ (handles negatives).

## Benchmark

GB10, PROBLEM.md perf shape (N=50000 window=1000); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**0.0380 ms**

## Efficiency sweep round 8 (2026-12-05)

Baseline re-measure: **0.0374 ms** (bench.cu at N=50000, window=1000).
Pathology: per-call `cudaMalloc`/`cudaFree` pairs for the prefix array,
scan partials, and the ordered-min scratch. Fixed with cached static
buffers. Re-bench: **0.0320 ms (-14%)**. CUDA harness bar PASS.
