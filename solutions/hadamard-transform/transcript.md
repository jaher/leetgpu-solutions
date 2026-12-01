# Transcript — Hadamard Transform (LeetGPU #103, medium)

## Goal

Fast Walsh-Hadamard transform per row of (B, N) with N a power of two:
log2(N) in-place butterfly passes `(a, b) → (a+b, a−b)`, then divide by
sqrt(N). tol 1e-4. Perf shape: B=8192, N=4096 (33.5M outputs, 12 passes).

## Design

Block per row; the row lives in shared memory for the whole transform:

- Stage the row into smem once (float4 vectorized loads when N % 4 == 0).
- Run all log2(N) = 12 butterfly passes in-place in smem: thread j handles
  the butterfly pair at `blk + (j mod 2h)` when it is the first element of
  the pair; `__syncthreads()` between passes.
- Scale by rsqrtf(N) and write back with float4 stores.
- Scalar fallback kernel for N % 4 != 0 (the N=1 and N=2 test cases).
- smem for N=4096 is 16KB — no opt-in needed under the 48KB static limit
  path, but the solve() sets the dynamic-smem attribute for larger N.

## Development

1. First build: PASS all 11 harness cases (N=1, 2, 4 handmade values,
   all-zeros, constant rows, random up to (256, 2048)).

2. Benchmark (GB10, B=8192, N=4096):

```
v1 smem 256thr (scalar io)      1.4629 ms
v3 smem 512thr (scalar io)      1.3154 ms
v4 smem + float4 io (256thr)    1.1874 ms   <- shipped
v5 float4 io + 512thr           1.1827 ms
v1 vs v4 max diff: 0
```

- float4 IO: 18% faster than scalar loads/stores (134MB read + 134MB
  write coalesce into 16B transactions).
- 512 threads: helps the scalar-io variant, neutral with float4 (the
  butterfly loop's stride-2h access pattern limits per-pass parallelism
  more than thread count).
- Global-traffic floor: 268MB / 273 GB/s ≈ 0.98 ms — v4 at 1.19 ms is at
  82% of the streaming floor; the remaining gap is the smem butterfly
  passes + syncs.

## Verification

```
$ ./harness/test.sh hadamard-transform
== hadamard-transform
PASS
$ ./harness/multiarch.sh hadamard-transform
== hadamard-transform: sm_90 OK
== hadamard-transform: sm_100 OK
```

## Teaching pass

- **FWHT in smem turns 24 passes into 1**: a naive global in-place
  implementation does log2(N) read-modify-write passes over DRAM
  (3.2GB here); staging the row once makes every pass smem-local and
  global traffic exactly one read + one write per row (268MB).
- **Butterfly indexing**: element j in pass h pairs with
  `blk + off + h` where `blk = (j/(2h))·2h`, `off = j mod 2h`; only
  elements with `off < h` perform the update (their partners are written
  by the same thread). One `__syncthreads()` per pass.
- **The 1/sqrt(N) normalization** is applied once at the end (rsqrtf),
  not folded into the butterflies — keeps every intermediate value
  exact in the same order as the reference.
- **float4 on both ends**: even when the compute is smem-bound, wide
  loads/stores cut the memory-phase time; with N % 4 != 0 rows (tiny N
  here), the scalar path costs nothing to keep.

## Vectorization round (audit 2026-11-29)

- Already vectorized in the shipped design: float4 global loads into the smem staging,
  log2(N) in-place smem butterfly passes, float4 scaled write-back (`N%4==0` gate with a
  scalar fallback kernel). The butterfly itself is smem-resident (global-load width is
  the only vectorization surface).
- **Checklist**: vectorized I/O ✓ (float4, N%4 gate); smem butterfly ✓; coalescing ✓.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale in source: the only vectorizable work is the smem staging and
output store, both addressed as base + row*N — for N % 4 != 0 every row
base is misaligned (float4 would fault), and the butterfly passes are
smem-resident scalar either way. N % 4 == 0 (perf shapes 4096/2048)
always takes the float4 staging path. Harness PASS.
