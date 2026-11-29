# Transcript — Fused QKV + RoPE + KV-cache Update (LeetGPU #115, medium)

## Goal

One LLaMA-style decode step: `qkv = x @ W_qkv` (x (B, d_model), W_qkv
(d_model, (H_q+2·H_kv)·D)); split into q/k/v heads; apply RoPE
(half-split convention, cos/sin from `cos_sin_cache[pos[b]]`) to q →
Q_out (B, H_q, D) and k → K_cache[b, h, pos]; write v unrotated to
V_cache[b, h, pos]. tol 1e-4. Perf shape: B=64, d_model=4096, H_q=32,
H_kv=8, D=128, S_max=2048 (GEMM 3.2 GFLOP, scatter 393K floats).

## Design

Two kernels:

1. **GEMM** — the register-blocked 64×64/4×4 kernel (grouped-gemm
   pattern) producing the (B, 6144) qkv buffer.
2. **RoPE + scatter** — block per batch row; threads cover
   (H_q + H_kv)·(D/2) pair indices: each thread loads cos/sin once for
   its pair, applies the half-split rotation to a q pair (→ Q_out) or a
   k pair (→ K_cache[b, h, pos]), then a second loop copies v into
   V_cache[b, h, pos]. positions[b] read once per block; the cache row
   base `((b·H_kv + h)·S_max + pos)·D` folds the 3D scatter into pointer
   arithmetic.

## Development

1. First build: PASS all 11 harness cases (tiny 1×4×1×1×2 shapes, zero-x,
   non-pow2 (30,100,5,5,6,30), (100,96,6,3,10,255), (64,512,8,2,64,512),
   (128,1024,16,4,64,1024), and the LLaMA-3-8B-shaped perf case).

2. Benchmark (GB10, B=64 d_model=4096 H_q=32 H_kv=8 D=128 S_max=2048):

```
v1 gemm + fused rope/scatter 256 (shipped)   0.4709 ms
v2 fused rope/scatter 512                    0.4916 ms
v3 separate q/k/v rope kernels               0.4914 ms
```

- v1 kept: the fused scatter kernel is one launch and ties/separates
  within noise across runs (0.482–0.496 first round, 0.471–0.492 second).
- The GEMM dominates (~0.42 ms of the total at 3.2 GFLOP ≈ 7.6 TFLOPS —
  the regblock kernel's sweet spot at K=4096); the scatter adds ~0.05 ms.
- Multi-arch compile checks: sm_90 OK, sm_100 OK.

## Teaching pass

- **Decode-step fusion**: one GEMM produces q, k, AND v from the same x
  row (the (H_q+2·H_kv)·D wide output); the RoPE/scatter kernel then
  routes each head to its destination — q to a fresh output, k/v into
  cache rows selected by `pos[b]`. One sync point, one intermediate.
- **RoPE half-split convention**: cache rows are
  `[cos(θ_0..θ_{D/2−1}), sin(θ_0..θ_{D/2−1})]` and the pair (t1, t2) =
  (dims j, j+D/2) rotates as (t1·c − t2·s, t2·c + t1·s). Off-by-one in
  the convention (interleaved vs half-split) is the classic RoPE bug —
  the tiny (D=2, S_max=1) case catches it.
- **V gets no rotation** — only q and k are position-encoded; v flows
  straight into the cache. Forgetting this fails the V_cache comparison
  immediately.
- **Cache scatter is a gather in reverse**: the destination row depends
  on pos[b]; with one block per batch row the position is a single smem/
  register broadcast and all head writes coalesce within the D-dim row.

## Vectorization round (audit 2026-11-29)

- The QKV + RoPE + KV-cache-update kernel writes per-head rows into the cache — row bases
  are D-aligned and the copy/rotate math is per-element (RoPE rotates (x,y) pairs with
  cos/sin). float4 would need paired-column rotation across the group; the smem staging +
  row-copy structure is already coalesced, and the harness sizes (small heads) are
  launch-bound. Recorded as evaluated-no-win; structure kept.
