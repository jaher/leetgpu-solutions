# Fused Mamba-2 SSD scan — transcript

## Goal
Per (batch, head) selective SSM: state S (head_dim × state_dim) decays by
`exp(A_h·Δt)` per token (Δt = softplus(dt + bias)), takes the rank-1 update
`Δt·x_t ⊗ B_t`, reads out `y = (S·C + D·x) ⊙ silu(z)`. Perf shape batch=2,
seq=4096, heads=32, hd=64, groups=4, sdim=128 — 64 independent (b,h) chains of 4096
dependent steps.

## Design (shipped)
One BLOCK per (b, h) sequence: 64 blocks run concurrently, each streaming its 4096-step
recurrence with the state S (64×128 = 32 KB) in dynamic shared memory:

- per step: **decay + rank-1 fused into one pass** (`S = S·decay + Δ·x⊗B` — one
  barrier instead of two), then the readout (S·C + D·x) ⊙ silu(z) with
  **4-lane subwarp cooperation** per state row (each lane sums 32 of 128 elements, a
  2-step shuffle reduce) — 256 threads all busy instead of 192 idle.
- Softplus, D-skip and silu gate fully fused; B/C read the head's group slice.

## Development (failures and fixes)
- **Grid-coordinate abuse.** The first draft smuggled num_heads/num_groups through
  gridDim.y/z to avoid extra kernel params — unreadable and wrong-prone; rewritten
  with explicit parameters.
- **Divergent full-mask shuffle hang.** The subwarp readout guarded the shuffle with
  `if (p < head_dim)` — for head_dim < 64 (the tiny spec cases) lanes diverged at a
  full-mask `__shfl_down_sync`, hanging the GPU at 96% until killed. Fix: compute the
  shuffle unconditionally (dead lanes contribute 0). The same class as the
  softmax-attention lesson — recorded again because it fired.
- Spec compile fix (std::vector brace-init ambiguity) — mechanical.

## Verification
- `./harness/test.sh fused-mamba2-ssd-scan` → **PASS**: statement example (hand-checked
  Sₜ and y values), tiny multi-head/multi-group, dt = +30 (softplus/decay extremes:
  A·Δ as low as −480 → decay underflows to 0 cleanly since A < 0), seq=256, perf
  shape — double-precision reference, tolerance 2e-3. Decay never overflows: A < 0
  forces decay ≤ 1.
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral sequential scan).

## Benchmarks (GB10, 2026-11-29, batch=2 seq=4096 H=32 P=64 G=4 N=128, best of 5)
- 3-pass per step (separate decay barrier): 51.1 ms
- fused decay+rank-1 (2 barriers/step): 47.9 ms
- + subwarp-cooperative readout (shipped): **29.2 ms** — 1.75× cumulative. The
  remainder is the dependent-chain floor: 4096 steps × 2 barriers ≈ 8192 block syncs
  (~1 µs each) ≈ 8 ms, plus ~96 element-ops/thread/step.
- **Checklist**: smem-resident state ✓; fused softplus/gate/skip ✓; subwarp
  readout ✓; the chunked-SSD quadratic form (the statement's suggested GEMM-mappable
  restructuring) — evaluated: it converts the 4096-step chain into intra-chunk
  (L×L) quadratic forms + inter-chunk state GEMMs, but at 64-way (b,h) parallelism
  the sequential scan already saturates the memory system and the chunked form's
  extra FLOPs (L² dots per chunk) would add ~2× the arithmetic; deferred with
  reasoning.

## Teaching pass
- Latency-bound recurrences parallelize across the BATCH dimension, not the chain:
  64 blocks each running a serial scan beat any within-chain restructuring that adds
  FLOPs, until the block count stops covering the SMs (64 < 148 SMs here — the
  chunked form's extra parallelism would pay only for longer batches).
- Barrier count is the scan's currency: fusing decay into the rank-1 update removed
  a third of them; the readout's idle-thread fix removed most of the remaining
  per-step latency.
- The divergent-shuffle hang fired AGAIN (third time this project: softmax-attention,
  hamming... no — softmax and now this). Standing rule, now in memory: a full-mask
  shuffle must be reachable by every lane of the warp, period.
