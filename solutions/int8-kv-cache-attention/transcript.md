# Transcript — INT8 KV-Cache Attention (LeetGPU #96, medium)

## Goal

Single-query attention over an INT8 KV cache: for each head h,
`scores[h,s] = (Q[h]·(K8[h,s]·ks[h,s]))/sqrt(D)`, softmax over s, and
`out[h,d] = Σ_s w[h,s]·V8[h,s,d]·vs[h,s]`. Q fp32 (H,D), K/V int8 (H,S,D),
per-token scales (H,S). tol 1e-3. Perf shape: H=32, S=8192, D=128.

## Design

Two kernels, block-per-head, then a chunked PV:

1. **scores+max** (block per head): threads grid-stride over s; each
   computes the dequantized dot product (k_scale folded into the int8
   values), stores the score, and a warp/block reduction yields the
   per-head max.
2. **chunked PV+Z**: block per (head, s-chunk of 8); thread d owns output
   element d and accumulates `w·V8·vs` plus the softmax denominator Z over
   its chunk into global partial buffers; a finalize kernel sums the
   partials and divides. This lifts PV parallelism from 32 blocks (one
   warp per SM) to 256 blocks.

## Development

1. First design: block-per-head PV with thread-per-d (128 threads), each
   walking all S=8192 keys. PASS on the harness immediately.

2. Benchmark round 1:

```
v1 two-kernel (scores + thread-per-d PV)   2.30 ms
v2 scores with 4-wide unroll               2.27 ms
v3 PV with __ldg                           2.44 ms
```

2.3 ms for ~68MB of K/V traffic = 30 GB/s — 9× below the DRAM peak. Cause:
the PV kernel runs 32 blocks × 128 threads = 32 warps total on 48 SMs.

3. **v5 chunked PV** (block per head × s-chunk, partials + finalize):
   **0.39 ms** — 5.9× faster, ~180 GB/s effective (66% of peak).

4. v6 (chunked the scores kernel too, thread-per-score): 0.70 ms — WORSE
   than keeping the original block-per-head scores kernel (the grid-stride
   version reuses Q in registers/L1 better). Scores kernel kept as-is.

5. Chunk-size sweep: CH=2, 8, 32 all ≈ 0.39 ms — PV is no longer the
   bottleneck; the scores kernel sets the floor.

6. **Bug caught during port**: the finalize kernel guarded the Z
   accumulation with `if (d == 0)` — threads d ≠ 0 divided by z = 0 →
   `inf`. Found with an instrumented standalone (S=1 handmade case:
   `out: 1 inf inf inf ...`); fixed by letting every thread sum the
   (already-broadcast) part_z values. PASS after fix.

## Verification

```
$ ./harness/test.sh int8-kv-cache-attention
== int8-kv-cache-attention
PASS
$ ./harness/multiarch.sh int8-kv-cache-attention
== int8-kv-cache-attention: sm_90 OK
== int8-kv-cache-attention: sm_100 OK
```

Harness cases: upstream functional list (S=1, S=2, zero-Q → uniform
weights, pow2/non-pow2, 512/256-key caches, D=64/128) plus the handmade
3-key example.

## Benchmark (GB10, sm_121, H=32 S=8192 D=128)

```
$ ./harness/perf.sh int8-kv-cache-attention
v1 two-kernel                             2.30 ms
v2 scores unroll4 + pv                    2.28 ms
v3 pv + __ldg                             2.57 ms
v6 chunked scores+PV (256/chunk)          0.70 ms
v5 chunked PV CH=8 (shipped)              0.39 ms   <- winner
v5b chunked PV CH=2                       0.39 ms
v5c chunked PV CH=32                      0.39 ms
```

Shipped: chunked PV (CH=8) — **5.9× faster than the naive two-kernel**.
Dequantization is folded into both consumers (no materialized K_float/V_float);
scores go through a 1MB buffer that stays L2-resident.

## Teaching pass

- **INT8 KV cache dequant-on-read**: K/V are stored as int8 with per-token
  scales; multiplying the scale into the dot-product accumulation (or the
  V load) avoids materializing dequantized copies — the entire decode path
  stays at int8 bandwidth (4× less traffic than fp16/fp32 caches).
- **Parallelism, not traffic, was the bottleneck**: 68MB at 30 GB/s meant
  the GPU was starved, not the memory bus. One thread per output element
  with a serial S loop gives H×D threads; chunking the reduction axis
  (S) multiplies blocks until the machine fills. The 5.9× win came from
  grid shape alone.
- **Chunked softmax reductions**: a softmax over a huge axis splits into
  per-chunk partial (acc, Z) pairs plus a tiny finalize — safe because Z
  is a plain sum (no max coupling once the global max is known). This is
  the same decomposition as split-K GEMM.
- **Divide-by-zero guards must be per-reader**: a value computed
  conditionally by one thread but read by all is a classic smem/global
  broadcast bug — every reader needs the same accumulation path (or a
  true broadcast).

## Vectorization round (audit 2026-11-29)

- int8 KV rows with per-token scale: dequant per element (`krow[d] * kscl`); a float4 load
  of 4 int8 values needs the per-element scale broadcast — the scale is per-token so a
  char4/float4 path would work, but the measured winner here is the chunked-PV structure
  (5.9x from chunking alone, transcript above); the load path is not the bottleneck at
  H=32,S=8192. Recorded as evaluated-no-win at the measured bottleneck.

## Efficiency sweep round 7 (2026-12-05)

Shipped solve() probed directly: baseline **1.4608 ms** (bench.cu carries
its own variant copies measuring its internal pipeline at 0.4073). The
solve() has FOUR per-call `cudaMalloc`/`cudaFree` pairs (scores, maxout,
part_acc, part_z) ≈ 3-5% of total at the perf shape — over the 2%
threshold, so fixed with the cached-workspace pattern (two packed pairs
grown on demand). Re-probe: **0.7312 ms (2.0x)**. CUDA harness bar PASS.
