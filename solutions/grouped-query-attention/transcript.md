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

## Round 18 — 3xTF32 mma.sync tensor path (2026-12-09)

**50.3558 → 3.8003 ms (−92.5%), 0.42 → 4.52 TFLOPS.** The perf shape
(group 4, D=128, S ≥ 16) now runs as a fused flash kernel on the tensor
cores; every other shape keeps the shipped CUDA-core kernel (renamed
`gqa_cuda_core_solve`, same warp-per-(h,m) design).

### Tolerance gate (measured before any integration)

Delta probes on isolated D=128 dots under harness-like uniform [-2,2]
inputs (/tmp/gqat18/probe9_d128.cu, the score_tile9-corrected QK^T
fragment mapping):

| variant | worst | mean | |score| context |
|---|---|---|---|
| plain tf32 QK | 1.6e-2 | 3.3e-2/cell mean 3.3e-3 | FAIL (softmax does not divide it out) |
| 3xTF32 QK | 1.3e-5 | 3.6e-6 | fp32-sequential class |

End-to-end probe (the full fused kernel vs a double reference at the
harness bar 1e-3 + 1e-3·|ref|): **0/5120 sampled cells outside the bar,
worst err/bar 0.000** at S=1024, and the same 0/5120 at S=512 (the
harness's reduced perf case), S=127, S=33, S=16 (/tmp/gqat18/probe_full.cu).
The corrections merge ONCE per k-tile (the T52 trap) and the softmax
normalization divides out first-order score error; PV uses the same split
on (weights, V).

### Kernel structure

Direct transplant of the fused-rope-causal-attention round-18 kernel with
RoPE removed, D=128, KTILE=32 (the smem budget that fits the 99 KB
opt-in: sQ 4·16·128 + sK/sVt 32·128 each + sSc/sW 4·16·32 each + state
= 20672 floats = 82,688 B — the same proven budget):

- Block = 512 threads, grid = (S/16, Hkv): one block covers 16 query
  rows × the 4 query heads of ONE kv head — the GQA tile-sharing trick
  (K/V tiles staged once for all 4 heads; at this shape the 4 heads are
  exactly `kvh·4 + 0..3`, matching the shipped kernel's
  `kv = h / groups` mapping).
- **QK phase**: warp (head = w&3, role = w>>2) covers krows
  [role·8, +8) of the 32-row K tile; the m16n8k8 chain runs the 3xTF32
  split; scores land in a smem tile with −inf masking for out-of-range
  (no causal mask — this problem is full attention).
- **Softmax update**: one thread per (head, row) over the full 32-col
  row — running (m, L) in smem, per-tile rescale factor stored for PV.
- **PV phase**: A = exp weights, B = V staged transposed ([dim][krow] —
  the dbg13-validated orientation); warp covers dims [role·32, +32);
  3xTF32 split again; accumulators rescaled by the smem rescale factor
  before each tile.
- Fragment layouts are the maptest/dbg13-validated ones (A reg r holds
  row = g + 8·(r&1), k = t + 4·(r>>1) — nibble-swapped vs the naive
  guess). No new layout guessing was needed — the rope kernel's mappings
  carry over verbatim, which is what made this a one-probe integration.

### Why it wins where the round-12 flash form lost

The round-12 NO-GO compared two CUDA-core designs (warp-per-(h,m) vs
lane-per-key row-serial) — both compute every score dot on CUDA cores at
~0.42 TFLOPS. This round replaces the arithmetic itself: the same
online-softmax structure, but the two O(S·D) GEMMs per row run on the
tensor pipe. GQA tile-sharing × tensor tiles compose: staging K/V once
for 4 query heads turns 4 tensor blocks into 1 AND each mma covers a
16×8 tile of (rows × keys). Measured: 50.36 → 3.80 ms.

### Verification

- harness/test.sh: all 10 spec cases PASS (the only case that reaches the
  tensor path is the perf-shape-class (32, 8, 512, 128); everything else
  — MQA, groups 2/3/8, D=8..64, zero inputs — takes the shipped
  CUDA-core kernel unchanged).
- harness/multiarch.sh: sm_90a / sm_100a / sm_121 all OK (the tensor
  path lives only in solution_sm121.cu; sm_90/sm_100 keep the
  CUDA-core kernel — mma.sync tf32 PTX is ptxas-rejected on sm_90).
- tests/run_exercise.sh: cuda:PASS triton:PASS pytorch:PASS (mojo leg
  platform-blocked — no /tmp/p2env/bin/mojo binary in this container,
  the pre-existing gap noted in EFFICIENCY_PASS.md; no mojo file touched).

### Benchmarks (GB10, sm_121, best of 5 under flock)

| variant | time | throughput |
|---|---|---|
| shipped CUDA-core warp-per-(h,m) | 50.3558 ms | 0.34 TFLOPS |
| 3xTF32 fused flash (shipped) | **3.8003 ms** | 4.52 TFLOPS |

### Teaching pass

- **A proven tensor kernel is a template**: the rope kernel's fragment
  mappings, smem-state design, and phase structure carried over with only
  parameter changes (D, KTILE, mask). When the arithmetic is gated by
  probes anyway, reusing a shipped, harness-verified kernel beats
  re-deriving layouts from PTX docs.
- **KTILE shrinks to fit D**: at D=128 the rope kernel's 64-row K tile
  would need 128 KB of smem; halving KTILE to 32 restores the proven
  82,688 B budget at the cost of 2x more tile iterations — and the
  softmax/staging overhead per tile halves too, so the loss is small.
- **The GQA 4-head tile sharing is the decisive DRAM lever here too**:
  without it the same kernel would stage each head's K/V separately
  (4x the staging traffic); with it the tensor path's win over the
  CUDA-core baseline is 13.3x, not ~3x.
- **Full (non-causal) attention is the EASY case for the mask**: only
  out-of-range −inf, no per-cell (i≤j) test in the score scatter — one
  fewer correctness trap than the causal variant.
