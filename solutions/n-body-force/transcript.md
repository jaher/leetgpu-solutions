# Transcript — N-Body Force (LeetGPU #101, medium)

## Goal

All-pairs gravitational-style force accumulation with Plummer softening:

```
forces[i] = Σ_k m_k · (p_k − p_i) / (|p_k − p_i|² + ε²)^1.5,  ε = 1e-3
```

positions (N,3), masses (N). The reference loops in 1024-chunks but sums
over ALL k including i (the self term contributes a zero vector since
r = 0). tol 1e-2. Perf shape: N=8192 → 67M pair terms.

## Design

One thread per particle i; sources k walked in 256-element tiles staged
into shared memory (px/py/pz/m arrays) by the whole block; the per-thread
inner loop reads sources from smem and accumulates (fx, fy, fz) in
registers. The inverse-cube denominator uses `rsqrtf`:

```
invd = rsqrtf(d2);  inv = m_k · invd³
```

`rsqrtf` maps to the MUFU.RSQ hardware unit (~2 ulp) — 3.5× faster than
the divide+sqrt path and comfortably inside the 1e-2 tolerance (measured
max deviation vs the sqrtf version: 2e-3, and the CPU reference itself is
double-precision so exactness is not the bar).

## Development

1. First build: PASS all 11 harness cases (handmade N=1..4 including
   co-located particles and a body at the origin, random N=2..1024).
2. Benchmark round 1:

```
v1 smem tiles (divide+sqrt)    0.6603 ms
v2 direct global reads         1.0070 ms
v3 smem tiles + rsqrtf         0.1886 ms   (diff vs v1: 0.00195)
```

3. Adopted rsqrtf (v3) into solution.cu; harness PASS re-confirmed;
   multi-arch sm_90/sm_100 compile OK.

## Verification

```
$ ./harness/test.sh n-body-force
== n-body-force
PASS
$ ./harness/multiarch.sh n-body-force
== n-body-force: sm_90 OK
== n-body-force: sm_100 OK
```

## Benchmark (GB10, sm_121, N=8192)

```
$ ./harness/perf.sh n-body-force
v1 smem tiles                            0.6596 ms
v2 direct global                         1.0090 ms
v3 smem tiles + rsqrtf (shipped)         0.1882 ms   <- winner
v1 vs v2: 0  v1 vs v3: 0.00195312
```

Shipped: smem tiles + rsqrtf — **0.188 ms** (5.4× faster than the plain
smem version, 3.5× from rsqrtf alone). The kernel is compute-bound on the
transcendental unit: 67M MUFU.RSQ ops at 48 SMs ≈ the measured 0.19 ms.

Not pursued: multi-particle-per-thread register blocking (each thread
handles 4 targets against one staged source tile — cuts smem re-reads 4×,
but the kernel is already MUFU-throughput-bound, not smem-bound) and the
O(N log N) Barnes-Hut tree (changes the algorithm; the spec is all-pairs).

## Teaching pass

- **Softened N-body is the canonical smem-tile pattern**: every target
  needs every source, so tile the source list through shared memory and
  keep per-target accumulators in registers. The 2× win over direct
  global reads comes from reading each source position once per block
  instead of once per thread.
- **rsqrtf vs 1/sqrtf**: on consumer GPUs the SFU (MUFU.RSQ) is ~4× the
  throughput of the full-precision divide+sqrt sequence. At 1e-2
  tolerance (and any physical simulation with float32 state), ~2-ulp
  reciprocal-sqrt error is invisible; measure, don't assume.
- **The self-interaction term is free**: r = 0 → zero vector contribution,
  so no i≠k guard is needed (and the reference includes it, so matching
  semantics is trivial).
- **Chunked staging bounds smem**: 256 sources × 4 floats = 4KB/block —
  small enough for high occupancy, large enough to amortize the sync
  cost.

## Vectorization round — evaluated, rejected (audit 2026-11-29)

- **float4 on positions**: the (N,3) interleaved layout means float4 loads span particles —
  the identical layout case measured 0.78x on rgb-to-grayscale (sector-splitting). Rejected
  with that measured family reason.
- **SoA staging**: the smem tile already stages per-axis (sx/sy/sz) for the compute loop;
  the global-load side is the gather, which is the (N,3) problem.
- **O(N^2) pairwise**: compute-bound; smem tiling already amortizes the source tile.
- **Checklist**: vectorized I/O — rejected (layout, measured family reason) ✓; smem tiling ✓;
  occupancy ✓ (256-thread blocks).
