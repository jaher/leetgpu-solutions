# Transcript — Grouped Query Attention (LeetGPU #80, medium)

## Goal

LeetGPU challenge 80: GQA — Q (num_q_heads, S, D), K/V (num_kv_heads, S, D),
num_q % num_kv == 0. Query head h uses KV head `h / groups`
(repeat_interleave semantics); per query head, full (non-causal) attention
`softmax(Q·Kᵀ/√D)·V`. Perf: 32 Q heads, 8 KV heads, S=1024, D=128
(LLaMA-3 8B style). tol atol=rtol=1e-4. Signature:

```c
extern "C" void solve(const float* Q, const float* K, const float* V, float* output,
                      int num_q_heads, int num_kv_heads, int seq_len, int head_dim);
```

## Design

ONLINE softmax (T36, FlashAttention-style): one warp per (q_head, query
position); the S×S score matrix is never materialized (32·1024·1024 fp32 =
128 MB would be the naive cost). Each lane keeps a running (max, sum,
partial-output) for its output elements; the warp sweeps keys once,
cooperatively computing each score (D-split dot + shuffle reduce, all lanes
get the score via `__shfl_sync`), then rescales the accumulator on max
updates: `acc = acc·exp(mx_old − mx_new) + p·V[n]`.

## Development

### Attempt 1: shared score row per head — cross-warp clobbering

The first draft materialized one score row per HEAD (scores[h][n]) — but
multiple warps (different query positions m of the same head) wrote the
same row concurrently. Caught in static review before running (the comment
in the first draft noted the conflict); rewritten as online softmax rather
than patched, since per-(h,m) rows would cost the 128 MB again.

### Attempt 2: D < 32 lane mapping

The lane-element mapping `i = e·32 + lane` needs D ≥ 32; the upstream
functional tests include D=4 and D=8 where `elems_per_lane = D/32 = 0` —
outputs never written:

```
gqa q=4 kv=1 S=1 D=8: mismatch at [1]: got 0, want -1.7171 (err/tol = 631.961)
```

Fix: `elems_per_lane = ceil(D/32)` with a guarded write (`i < D`) — for
D < 32 each lane owns at most one element and the extra lanes idle. The
score dot (`i = lane; i < D; i += 32`) already handled small D. Retest:

```
$ ./harness/test.sh grouped-query-attention
== grouped-query-attention
PASS
```

Harness: the ten upstream shapes (MQA single token, zero inputs, non-
power-2 S, MHA-equivalent, MQA 255, groups=4/3/1, perf shape at S=512 for
CPU-reference cost); CPU reference in double; tolerance 1e-3.

### Variant exploration (per PERFORMANCE.md)

- Materialized scores + two-pass softmax: rejected (128 MB intermediate at
  the perf shape; also the cross-warp conflict above).
- Shared-memory K/V tiles: the warp re-reads K/V per query position —
  K row (D=128, 512 B) is broadcast within the warp (all lanes read the
  same k[i] for the score dot), so L1 serves it; the V walk is strided per
  lane (coalesced across lanes). Shared staging would help a multi-warp
  tile design; recorded as the next step.
- Tensor cores (fp32 → tf32): rejected on the 1e-4 precision bar
  (batched-matmul evidence). bf16/fp16 would change the dtype contract.
- Per-arch note: the online-softmax structure is portable across sm_90/
  sm_100/sm_121; Hopper WGMMA or Blackwell tcgen05 paths would restructure
  the score computation into tensor-core tiles — recorded as the per-arch
  ceiling, compile-verified separately in the matmul-family solutions.

## Verification

sm_90/sm_100 compile-verified. Toolchain: nvcc 13.0, `-O3 -arch=sm_121
-Xptxas -O3`, GB10.

## Teaching pass

- Online softmax (T36) removes the S² memory term entirely — the
  rescale-on-max trick (`acc·exp(Δ)`) is what makes a single pass exact
  (in exact arithmetic) vs. the two-pass baseline.
- GQA's repeat_interleave means `kv_head = q_head / groups` — an integer
  divide per (h), not a memory gather. MQA (num_kv=1) and MHA (num_kv=q)
  are the two extremes the harness covers.
- Small-D attention (D=4..8) breaks lane-tiling assumptions; the
  `ceil(D/32)` + guarded-write form covers all D uniformly.

## Benchmark

GB10, PROBLEM.md perf shape (32 q-heads, 8 kv-heads, S=1024, d=128); 5-rep best per run, 3 runs, best of
all runs (bench.cu, generated 2026-12-02 to close the techniques-coverage
M27 evidence gap — this problem previously had no recorded number).

**51.6629 ms**
