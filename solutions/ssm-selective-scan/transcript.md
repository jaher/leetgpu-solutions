# Transcript — SSM Selective Scan (LeetGPU #94, medium)

## Goal

Mamba-style selective scan: per (b, d) pair an independent linear recurrence
over d_state channels n, walked over T time steps:

```
h_t[n] = exp(delta[b,t,d] · A[d,n]) · h_{t−1}[n] + delta[b,t,d] · B[b,t,n] · u[b,t,d]
y[b,t,d] = Σ_n C[b,t,n] · h_t[n] + skip[d] · u[b,t,d]
```

u/delta (B,T,D) with delta > 0, A (D,N) < 0, B/C (B,T,N), skip (D).
tol 1e-3. Perf shape: B=4, T=4096, D=512, N=16 — 2048 independent
recurrences × 4096 sequential steps.

## Design

The recurrence is inherently serial in t (each step's h feeds the next), so
the parallelism axis is the (b, d, n) channel space. Design: **one warp per
(b, d)** — lane n < d_state holds h[n] in a register for the whole scan:

- Per step t: every lane reads delta[b,t,d] and u[b,t,d] (same address —
  L1 broadcast), lane n updates
  `h = expf(dt·A[d,n])·h + dt·B[b,t,n]·u`.
- Output: lane n contributes `C[b,t,n]·h[n]`; a 5-step shuffle reduction
  sums the 16 lanes; lane 0 writes `y = Σ + skip[d]·u`.
- h never touches global memory; no atomics; A[d,n] loaded once into a
  register before the loop.
- `__ldg` on the four streamed arrays (delta, u, B, C) routes them through
  the read-only cache.

## Development

1. First build: PASS all 11 harness cases immediately (single token, tiny,
   zero-u, zero-delta, pow2/non-pow2, d_state=16, realistic shapes).

2. Benchmark round 1:

```
v1 warp-per-bd (8 warps/block)     3.2428 ms
v4 warp-per-bd (16 warps/block)    3.2384 ms
v2 block-per-bd (16 threads)       5.1641 ms
v3 warp-per-bd + __ldg             2.6041 ms
```

- v2 (block-per-(b,d), 16 threads/block) is 59% slower — 16-thread blocks
  give the GPU 2048 blocks of 0.5 warps, terrible occupancy and no warp
  parallelism for the reduction (smem round trip per step).
- 16 warps/block ≈ 8 warps/block (same occupancy regime).
- `__ldg` is a real 20% win here: delta/u/B/C are pure read streams
  re-read by every (b,d) warp in flight; routing them through the
  read-only path relieves pressure on the default cache hierarchy.

3. Adopted `__ldg` into solution.cu; re-ran the harness (PASS), then the
   official perf run:

```
v1 warp-per-bd (8 warps/block)               3.1652 ms
v4 warp-per-bd (16 warps/block)              3.1658 ms
v2 block-per-bd (16 threads)                 5.2371 ms
v3 warp-per-bd + __ldg (shipped)             2.5167 ms
```

4. Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Verification

```
$ ./harness/test.sh ssm-selective-scan
== ssm-selective-scan
PASS
$ ./harness/multiarch.sh ssm-selective-scan
== ssm-selective-scan: sm_90 OK
== ssm-selective-scan: sm_100 OK
```

## Benchmark (GB10, sm_121, B=4 T=4096 D=512 N=16)

Shipped: warp-per-(b,d) with `__ldg` — **2.52 ms**, 22% faster than the
plain warp design and 2.1× faster than the block-per-(b,d) layout. The
scan is sequential-over-t by definition; per-step cost is ~5 register ops
+ 4 cached loads + a 16-lane shuffle reduce — at 2048 warps in flight the
kernel is latency-tolerant and stream-bandwidth bound.

Not applicable this round: chunked parallel scan (Blelloch over t) — it
would store h for all T (537MB) or recompute chunks; with only 2048
channels the sequential-warp design already saturates the useful
parallelism. Recorded as the alternative considered.

## Teaching pass

- **Selective scan = batched first-order linear recurrence**: the Mamba
  update h ← exp(δA)h + δBu is exactly h_t = a·h_{t−1} + b per channel —
  the same shape as the linear-recurrence problem, just with 2048
  independent channels × 16 states.
- **Put the serial dimension in the loop, the parallel dimension in the
  grid**: recurrences reward designs where the sequential axis is a
  per-thread loop and everything else fills the machine. One warp per
  (b, d) puts N states in lanes (registers) and T in the loop.
- **Warp-per-row beats block-per-row for small fixed widths**: a 16-lane
  problem per (b, d) is half a warp; giving it a whole block wastes 15/16
  of the block's threads and forces a smem reduction per step. A warp
  does the same reduction with shuffles, in registers, no sync.
- **__ldg on re-read streams**: when many warps read the same stream
  (delta/u are shared by the 16 lanes of a warp; B/C re-read across t),
  `__ldg`'s read-only path measurably helps (~20%) even when the data
  technically fits in caches.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- Selective-scan recurrence (h[t] = a*h[t-1] + b*x[t] per channel with chunk-parallel
  carry composition): per-step dependency defeats in-chunk vectorization exactly as in
  gae-reverse-scan; the SSM re-read streams benefit from __ldg (measured +20% in the
  original session, already shipped).
- **Checklist**: vectorized I/O — rejected (recurrence dependency) ✓; __ldg ✓ (measured).
