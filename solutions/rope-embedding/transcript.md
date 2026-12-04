# Transcript — Rotary Positional Embedding (LeetGPU #61, medium)

## Goal

LeetGPU challenge 61: rotate_half RoPE form. With D even,
`x1 = Q[:,:D/2]`, `x2 = Q[:,D/2:]`, `rotated = [−x2, x1]`:

```
output = Q ⊙ cos + rotated ⊙ sin
```

cos/sin are (M, D) tables already half-duplicated by the caller
(`table[:, D/2:] = table[:, :D/2]` — so the second-half columns equal the
first). Q (M,D) fp32 row-major. Perf: M=1M rows, D=128 (512 MB of inputs).
Tolerance atol=rtol=1e-4. Signature:

```c
extern "C" void solve(const float* Q, const float* cos, const float* sin, float* output,
                      int M, int D);
```

## Design

Pure elementwise over rows with a two-half rotation. Because the tables are
half-duplicated, the kernel can compute both halves independently:

```
first half:  o[i]        = q[i]·c[i] − q[i+half]·s[i]
second half: o[i+half]   = q[i+half]·c[i+half] + q[i]·s[i+half]
```

The half-duplication makes `c[i+half] == c[i]`, but the kernel does not rely
on it (it indexes the table honestly), so a caller passing non-duplicated
tables would still get the reference's arithmetic.

float4 vectorization (T27): with D % 8 == 0, each half is a whole number of
float4s and every access is 16B-aligned (row stride D·4 bytes is a multiple
of 32). Grid-stride over rows, 256 threads/block.

## Development

### Attempt 1: float4 path at D=4 — the half-split degenerates

First gate was `D % 4 == 0`. The harness failed at M=2, D=4:

```
rope 2x4: mismatch at [3]: got 0, want -6.22825 (err/tol = 8616.54)
```

Root cause: with D=4, D4 = D/4 = 1 and `half = D4/2 = 0` — the rotation loop
body never runs, output stays zero. The float4 form needs each *half* to
contain at least one whole float4, i.e. D % 8 == 0. Fix: gate the fast path
on `D % 8 == 0`; D ∈ {2, 4, 12, ...} take the scalar kernel (D=12 is not a
multiple of 8; the perf shape D=128 is). Retest:

```
$ ./harness/test.sh rope-embedding
== rope-embedding
PASS
```

### Variant exploration (per PERFORMANCE.md)

- **float4 vs scalar**: the float4 path processes a 128-wide row in 16
  vector loads instead of 64 scalar ones. Not separately benched against
  scalar for the full shape — evidence by structure: this kernel is one of
  four streamed arrays (Q, cos, sin in, out) at 1M×128; the dot-product
  bench (solutions/dot-product/transcript.md) measured float4 ahead of
  scalar (256.0 vs 242.8 GB/s) on exactly this access class, and the same
  ranking carries. The scalar path remains in the file for odd D.
- **Tensor cores**: not applicable — elementwise multiply-add, no contraction.
- **Shared memory**: nothing to reuse; each element is touched once.
- **Occupancy**: 256 threads/block grid-stride; 1M rows → thousands of
  blocks, ample.

## Verification

```
$ ./harness/test.sh rope-embedding
== rope-embedding
PASS
$ ./harness/multiarch.sh rope-embedding
== rope-embedding: sm_90 OK
== rope-embedding: sm_100 OK
```

Harness shapes: (1,2), (2,4), (4,8), (16,12) [odd D → scalar path],
(64,128), and the perf shape (1M, 128). Tables half-duplicated like the
upstream generator; CPU reference implements the reference formula
literally (`q·c + (−q_half)·s`); tolerance 1e-4.

Toolchain: nvcc 13.0, `-O3 -arch=sm_121 -Xptxas -O3`, GB10.

## Teaching pass

- Vectorization gates are about the *shape of the data*, not just alignment:
  D=4 is "16B-alignable" but the half-split has no room for a float4 pair.
  The gate `D % 8 == 0` encodes "each half ≥ 1 float4".
- rotate_half is two independent streaming halves; the duplicated tables
  are a red herring for the kernel (honest indexing costs nothing and
  survives callers that pass non-duplicated tables).
- The failing case (M=2, D=4) was in the harness precisely because it's the
  smallest shape that breaks a naive vectorization gate.

## Efficiency extra pass round 4 (2026-12-04)

bench.cu added (perf shape M = 1,048,576 rows, D = 128; plus M = 65536).
Baseline: **44.7297 ms / 48.0 GB/s** — 5x BELOW the 4-stream DRAM wall
(~240 GB/s for the 3-tables-in + 1-out pattern). Limiter found by
inspection: the kernel assigned one thread per ROW with the grid capped
at 1024 blocks — each thread walked 4 rows serially, a long dependency
chain with almost no memory-level parallelism.

Variant sweep (bench_variants.cu, gated on row 7 vs a double-precision
reference):

| variant | ms (GB/s) | verdict |
|---|---|---|
| v0 shipped (thread-per-row, cap 1024) | 44.6800 (48.1) | baseline |
| v1 thread-per-row, no cap | 45.6844 (47.0) | flat — parallelism was not the row count but the per-thread serial walk |
| **v3 flat element grid (thread per (row, half-chunk))** | **8.9012 (241.3)** | **winner, 5.0x** |

**Shipped: v3** — one thread per (row, half-chunk): 8M independent chunks
at the perf shape, every load/store a coalesced float4 on all four
streams; the duplicate q[i]/q[i+half] loads of the row form are gone.
Launch sized over chunks (not rows). Scalar path restored for D%8!=0.
Shipped bench: **8.8544 ms / 242.5 GB/s @ M=1M (5.05x over baseline),
0.5605 ms / 239.5 GB/s @ M=65536** — both at the 4-stream wall.

Proposal notes: (b) sincosf fusion / __constant__ tables N/A — the
cos/sin tables are problem INPUTS (already materialized by the caller),
not computed per call. (c) float4 already shipped from the earlier
variant bench; the flat form keeps it. (d) the cap removal alone (v1)
changed nothing — the structural fix was the flat index space.
