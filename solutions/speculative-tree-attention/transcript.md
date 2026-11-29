# speculative-tree-attention — transcript

## Goal

LeetGPU #132 (hard). Verification attention for tree-based speculative
decoding (Medusa/EAGLE/SpecInfer): T draft-tree nodes score in one
pass; node i attends to all P context tokens plus its ancestors-or-self
in the draft tree (`parents[i] < i`, −1 = context child). Perf shape
P=8192, T=64, H=32, D=128 — 4.3 GFLOP, 268 MB of context KV.

## Design

Two kernels:

1. **`ta_mask`** — one thread per node walks `parents[]` to the root
   (chain ≤ T = 128) and packs the ancestor-or-self set into two uint64
   words. O(T) per node, trivial.
2. **`ta_attn<D>`** — block per (8 nodes, head), 256 threads: the 8
   warps share ONE head's context rows, so each CHUNK=128-row context
   tile is staged once cooperatively (8× less context traffic than
   warp-per-node staging) and consumed by 8 warps, each with its own
   node's query. Two-pass online softmax with per-warp score slots
   (`s_sc[warp·CHUNK + r]`). The tree pass then walks the node's mask
   bits (`__ffsll` loop), reading K_tree/V_tree rows directly from
   global (chain ≤ 128 rows — no staging worth it) with the same online
   (m, L, acc) state, and writes the normalized output.
- smem sized from a runtime chunk = min(128, 23552/(2D)) — D=256 fits
  96 KB with per-instantiation opt-in.

## Development with failures

1. **The cross-warp score race from #148, again** — the first cut cached
   tile scores in a single `s_sc[CHUNK]` array written by all 8 warps
   (each warp's pass 1 for its own node): node 1's pass 2 read node 0's
   score. Signature: the statement example failed with node 1's output
   = the plain mean of the three V rows (all e-values equal), while
   per-step debug prints showed correct scores and a hand-traced online
   combine. The state print after the ctx pass (`Lacc = 2.028 = e^{0.7071}`
   for a node whose score was 0) nailed it: warp 1 read warp 0's score.
   Fix: `s_sc[warp·CHUNK + r]` — the #148 lesson, now a reflex: **any
   smem scratch written inside a warp-per-row kernel is per-warp or it's
   a race.**
2. **Template-D vs runtime-D staging OOB** — D=1 fell to the default
   `<256>` instantiation whose staging loop read 256-wide rows from a
   1-wide tensor: illegal memory access on the min case. Fix: runtime
   `Dr` parameter guards every tensor touch; the template only sizes
   registers/smem. **Dispatch defaults must clamp the WORK to the
   actual parameter, not just the register layout.**
3. **Per-instantiation smem opt-in (the #152 lesson, second occurrence)**
   — the deep case (D=64, 69.6 KB smem) launched with
   cudaErrorInvalidValue until `<64>` got its own cudaFuncSetAttribute.

## Verification

- `harness/specs/speculative-tree-attention.cu`: statement example
  (hand-checked 6 values), min (1 node/1 token/1 dim), pure chain
  (reversed-mask trap), three roots, negative-only V, big scores (±6
  inputs), wide tree (branching 2), deep random tree (D=64), D=256
  bucket, perf shape — full (head, node) sweeps for small cases,
  sampled for big ones, against a CPU double reference walking each
  node's ancestor chain. Tolerance 1e-4 + 1e-4 rel (platform atol/
  rtol). All 10 cases PASS; 3 consecutive identical runs (race gone).
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at P=8192, T=64, H=32, D=128, best of 5:

| variant | time | throughput |
|---|---|---|
| shared-tile ctx pass + masked tree pass | **18.98 ms** | 0.23 TFLOPS, 14 GB/s |

268 MB of context KV staged once per 8-node group → the warp-level
context re-read is 8× amortized; the residual traffic (8 warps × same
tile) is smem-served. The tree pass is negligible (T=64 rows × 32
heads). 0.23 TFLOPS is the family's warp-per-row rate at D=128 with
two passes.

## Teaching pass

- **Tree masks from parent pointers are a prepass, not a loop** — one
  thread per node walking to the root packs an ancestor bitmask in
  O(depth); the attention kernel then reads bits with `__ffsll` in a
  branchless pop-and-clear loop. The `parents[i] < i` precondition
  makes the forward walk exact.
- **The ancestor set joins the softmax as extra keys** — the online
  (m, L, acc) state carries straight through: context tiles first,
  then the node's chain from global. No need to materialize the
  concatenated (P+T) score row the reference builds.
- **Same-race, third sighting (#148, #95's bank conflicts aside, now
  #132)**: shared mutable smem in warp-per-row kernels. The signature
  is always "per-row debug values correct, outputs wrong, other rows'
  values bleed in". The fix is mechanical: index scratch by warp.
- **Runtime-vs-template dimension split**: template parameters size
  registers and smem; a runtime parameter must guard every tensor
  access. The `default:` template bucket exists for odd dims — it must
  clamp its work, not just its accumulators.
