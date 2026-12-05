# turboquant-attention — transcript

## Goal

LeetGPU #95 (hard). Attention scores against a TurboQuant-compressed KV
cache: each key was rotated (orthogonal Π), scalar-quantized to a shared
C-centroid codebook (`K_idx` uint8 per coordinate), and given a 1-bit QJL
residual sketch (σ = sign(S_mat·r) int8, γ = ‖r‖ fp32). Dequantize:
`K̃ = codebook[K_idx]·Π + (√(π/2)/D)·γ·σ·S_mat`; scores = Q·K̃ᵀ (fp32, no
softmax/scaling). Perf shape B=32, S=32768, D=128, C=16.

## Design

**Algebraic regrouping so no key vector is ever materialized.** Expand the
two matrix products against Q:

```
scores[b,s] = Σ_d cb[K_idx[s,d]]·(Q_b·Π[:,d]) + scale·γ_s·Σ_d σ[s,d]·(Q_b·S_mat[:,d])
```

The Π and S_mat projections collapse into per-(b,d) vectors — two tiny
GEMMs (B×D each, 1 MFLOP) in `tq_precompute`. What remains is, per (b,s)
pair, a D-dot of `codebook[K_idx]` against `QPi[b,:]` plus a γ-weighted
int8-sign dot of `σ[s,:]` against `QS[b,:]` — fused into one kernel.

`tq_score_kernel`: block = 256 threads over an s-chunk of 16 rows × all
B ≤ 32 queries; thread owns (r0 = tid/32, b = tid%32) and does the full
D-dot for two rows (r0, r0+8) — 512 (s,b) pairs per block. The key side
is **pre-decoded during staging**: `s_kv[r][d] = codebook[K_idx]` and
`s_gsg[r][d] = scale·γ_r·σ[r][d]` as fp32 in smem — the dot loop is two
LDS + two FMA per element with no dependent codebook lookup. Row strides
padded to `DP = (D & ~3) + 4` (float4-aligned, bank-conflict-free).

## Development with failures

1. **Block-per-s with 256-thread reduce: 5.1 ms** (first cut) — one
   128-element dot per 256-thread block; launch and reduce overhead
   dominated. Warp-per-(s,b) butterfly: 1.1 ms.
2. **Block-per-s with B warps (b = warp id): 0.78 ms** — but I launched
   256 threads while B=16 needs 16 warps: `warp >= B` silently dropped
   rows 8–15, output stayed 777 in the D256 case. Signature: exactly the
   upper half of rows missing. Fix: launch B·32 threads.
   **A "warp w handles b=w" mapping requires blockDim.x = B·32 — size
   the block from the parameter, not from habit.**
3. **Thread-per-pair with all-B smem staging (the keeper): 2.44 ms on
   the first correct version** — a 32-way bank conflict: the 32 b-rows
   sat exactly 128 floats (128 banks) apart, so every same-d access
   across b hit one bank. +1 padding: 0.44 ms (5.5×). **In smem-tile
   designs where a thread dimension walks whole rows, the row stride
   mod 32 banks is the design constraint — check it before benchmarking
   anything else.**
4. **Dependent codebook lookup**: `codebook[kirow[d]]` is LDS-then-LDS
   (index load feeds the value load) — pre-decoding K_idx into floats
   during staging: 0.433 → 0.376 ms.
5. **float4 vectorization** with `DP = (D & ~3) + 4`: 0.376 → 0.281 ms.
6. **Reading QPi/QS from global instead of smem staging: 0.66 ms —
   worse.** The L1 broadcast hypothesis lost: each block re-reads 32 KB
   of QPi/QS from L1/L2 with no reuse guarantee across blocks, and the
   extra global latency stalls the dot loop. Reverted. Smem staging of
   the per-b vectors is worth 2.3× here.

## Verification

- `harness/specs/turboquant-attention.cu`: statement example (hand-checked
  6 values, Π=S_mat=I, γ=0), 1×1 D=1, zero-query, pow2 8×64×64×16,
  D=50/C=256 (both bounds), D=256, realistic 16×4096, perf shape
  32×32768×128×16 — sampled cells against a CPU double reference that
  re-derives QPi/QS per cell (O(B·S·D²) full reference is too slow for
  the big cases; sampled cells still exercise the full formula).
  Tolerance 1e-3 + 1e-3 rel (platform atol/rtol). All PASS.
- The spec includes a full TurboQuant **encoder** (Gram-Schmidt rotation,
  nearest-centroid quantization with jitter for tie-breaking, residual
  γ/σ computation) mirroring challenge.py — the compressed inputs are
  realistic, not random bytes.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at B=32, S=32768, D=128, C=16, best of 5:

| variant | time | throughput |
|---|---|---|
| block-per-s, 256-thread reduce | 5.10 ms | — |
| warp-per-(s,b) | 1.10 ms | — |
| warp-per-(s,b), block-per-s re-read | 0.78 ms | (broken half-B launch) |
| thread-per-pair, padded smem | 0.44 ms | — |
| + pre-decoded fp32 key side | 0.38 ms | — |
| + float4 row loads (shipped) | **0.28 ms** | 0.96 TFLOPS, 45 GB/s |

18× cumulative. The kernel is LDS-throughput-bound: 4 LDS.128 per 8 FMAs
in the inner loop. DRAM floor is ~0.06 ms (13 MB of compressed inputs +
4 MB output); the gap to 0.28 is the smem stage traffic (each block
stages 33 KB of QPi/QS amortized over 16 s-rows). The obvious next step
— mma.sync m16n8k8 on the dequantized smem tiles — would turn the dot
loop into tensor-core work, deferred as G36.

## Teaching pass

- **Regroup the algebra before touching the GPU.** The statement reads
  "dequantize the keys, then dot" — materializing K̃ (S×D fp32, 16 MB)
  and a B×S GEMM would be the literal reading. Expanding the projections
  into QPi/QS first turns the whole problem into per-row dots against
  precomputed vectors — no 16 MB intermediate, one fused kernel.
- **Bank conflicts are a design-time constraint, not a tuning knob.** The
  unpadded layout was correct and 5.5× slower; nothing about it looked
  wrong. When a kernel's measured throughput sits far below its traffic
  estimate, compute row-stride mod 32 before touching anything else.
- **Pre-decode dependent lookups during staging.** `codebook[byte]` in
  the hot loop is an LDS latency chain per element; moving the lookup
  into the staging phase (where it's one pass over cold data) converts
  the hot loop to straight fp32 LDS+FMA. The same trick as #140's smem
  LUT, taken one step further: don't just move the table to smem —
  resolve the indices entirely.
- **L1 broadcast is not free smem.** Replacing the per-b smem stage with
  direct global reads cost 2.3×: L1 hits still carry full memory
  latency, and the dot loop has nothing to hide it with. Stage the
  working set in smem when the same vectors serve a whole block.
- **Launch geometry must derive from the parameter it maps** (the B·32
  lesson, third time this session family: RoPE grid, f32 downcast, now
  warp-per-b). If warps map to a parameter dimension, blockDim is that
  parameter — not 256.

## Efficiency sweep round 10 (2026-12-05)

Baseline re-measure: **0.278 ms** (bench.cu at the perf shape). Pathology:
two per-call `cudaMalloc`/`cudaFree` pairs (quantized-Q scratch). Fixed
with the cached-workspace pattern. Re-bench: **0.273 ms (-1.8%)** — small
but the kernel is only 0.27 ms total. CUDA harness bar PASS.
