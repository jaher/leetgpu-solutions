# Transcript — Weight Dequantization (LeetGPU #64, medium)

## Goal

LeetGPU challenge 64: tile-scaled dequantization
`Y[m,n] = X[m,n] · S[m/T, n/T]` where T = TILE_SIZE and S is
ceil(M/T) × ceil(N/T). fp32. Perf: 8192×8192, T=128 (64M outputs, 4096
scales — a 16384:1 fan-out from scales to outputs). Tolerance atol=rtol=1e-5.
Signature:

```c
extern "C" void solve(const float* X, const float* S, float* Y, int M, int N, int TILE_SIZE);
```

## Design

float4 output path when `N % 4 == 0 && T % 4 == 0`: each float4 group of
columns shares one scale (n/T is constant across the 4 columns when T is a
multiple of 4), so the kernel does one S lookup per 4 outputs and one
vectorized X read / Y write. Grid-stride over the flat (M × N/4) output
space. A scalar grid-stride kernel covers ragged shapes (N not divisible by
4, or T < 4).

## Development

### Correctness reasoning before the run

The scale-index mapping is the whole problem: `S[(m/T)·s_cols + (n4·4)/T]`.
For the ragged cases (M=5,N=7,T=2) the ceil-shaped S still indexes
consistently because m/T and n/T floor toward the tile origin — matching the
reference's `repeat_interleave` + slice exactly. The harness includes
exactly those cases (5×7 T=2; 64×63 T=8 with N%4≠0 forcing the scalar path).

### Variant exploration

- **float4 vs scalar**: same cross-reference evidence as rope-embedding
  (dot-product bench: float4 256.0 vs scalar 242.8 GB/s on streamed fp32);
  here the win is larger because the S lookup amortizes 4× (one shared load
  per float4).
- **Shared memory for S tiles**: S is 4096 floats for the perf shape —
  16 KB, fits smem, and every block re-reads its tile rows. But with
  grid-stride over the flat space a block's (m/T) span is unbounded; per-row
  blocks would be needed to exploit it. At 8192² the kernel is
  bandwidth-bound (2 in + 1 out streams ≈ 800 MB) and S re-reads hit L2
  (16 MB SLC holds all 16 KB of S easily). Not worth the restructure;
  recorded as considered.
- **Tensor cores**: not applicable (elementwise scaling).

### Verification

```
$ ./harness/test.sh weight-dequantization
== weight-dequantization
PASS
$ ./harness/multiarch.sh weight-dequantization
== weight-dequantization: sm_90 OK
== weight-dequantization: sm_100 OK
```

First try. Harness: (4,4,T=2), (5,7,T=2) ragged, (16,16,T=16), (100,64,T=4)
[float4 boundary], (64,63,T=8) [scalar path], perf (8192,8192,T=128); CPU
reference applies the same floor-division tile indexing; tolerance 1e-5.

## Verification

As above — PASS on GB10 (sm_121), nvcc 13.0, `-O3 -Xptxas -O3`.

## Teaching pass

- The fan-out structure (few scales, many outputs) makes the scale lookup
  the natural thing to amortize: one S load per float4 instead of per
  element. The gate `T % 4 == 0` is what makes the amortization *valid*.
- `repeat_interleave` semantics = floor-division indexing. Deriving
  `S[m/T][n/T]` from the reference's expand-then-slice is safer than
  reimplementing the expand.
- Ragged tiles (5×7 T=2) exercise ceil-shaped S with floor-division
  indexing; the reference's `[:M, :]` slice after interleave is exactly the
  floor behavior.

## Vectorization round (audit 2026-11-29)

- Already vectorized where the layout allows: the scale-multiply pass uses float4 on
  4-aligned column groups with the ceil-grid tiling (the S-grid fix from the original
  session); int8/fp8 weight reads are byte-wide by dtype (int8 loads can't widen to
  float4 without conversion, and the dequant multiply is per-element).
- **Checklist**: vectorized I/O ✓ (float4 fp32 side, alignment-gated); dequant-in-kernel ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

The `N % 4 == 0 && TILE_SIZE % 4 == 0` all-or-nothing gate is split: the
float4 path now ALWAYS runs when N % 4 == 0 (row bases aligned). Within a
float4 group the scale is constant only when TILE_SIZE % 4 == 0 (fast
single-scale load); otherwise each component gathers its own scale
scalar-ly — 3 of 4 memory streams (X read, Y write) stay vectorized for
ragged TILE_SIZE, which previously downgraded the ENTIRE matrix to scalar.
N % 4 != 0 remains a scalar alignment fallback (row bases misaligned,
float4 stores would fault).

Bench (8192x8192, 512 MB traffic): T=128 2.574 ms (209 GB/s); T=100
(ragged TILE_SIZE, new per-component path) 2.566 ms (209 GB/s) — the
extra 4 scale lookups per group are invisible against the X/Y streams.
Harness PASS on all spec cases incl. T=2/T=4 (ragged) and the N=63
scalar case. bench.cu added (both T values).
