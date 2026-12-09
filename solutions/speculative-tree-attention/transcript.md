# speculative-tree-attention — transcript

## Goal

LeetGPU #132 (hard). Verification attention for tree-based speculative
decoding (Medusa/EAGLE/SpecInfer): T draft-tree nodes score in one
pass; node i attends to all P context tokens plus its ancestors-or-self
in the draft tree (`parents[i] < i`, −1 = context child). Perf shape
P=8192, T=64, H=32, D=128 — 4.3 GFLOP, 268 MB of context KV.

## Design (round 21: 3xTF32 tensor flash)

**Structural insight.** Every node attends to ALL P context tokens — only
the tree part is node-specific and it is tiny (≤128 rows). The context
contribution is therefore a full T×P×D GEMM pair per head (QK^T then
W·V), 2·T·P·D·2 = 8.6 GFLOP at the perf shape — a genuine tensor-core
workload the shipped warp-per-row kernel executed at 0.24 TF.

**Unification: the tree is one more masked key tile.** The key loop runs
over context keys [0, P) then tree keys [0, T) as 64-key tiles; tree
tiles stage K_tree/V_tree and mask each score cell by the node's
ancestor bitmask (the `ta_mask` prepass, 2×uint64 per node) —
non-ancestors get −inf, exp() gives exactly 0, so the online-softmax +
PV machinery is the IDENTICAL code for both key sources. No separate
tree pass, no per-chain dot loops.

**Geometry** (`sta_tensor_kernel`, 512 threads = 16 warps, grid
(⌈T/64⌉, H)): each block covers 64 query rows of one head and streams
that head's K/V exactly once (268 MB total = the KV size itself, the
traffic floor; row-splitting the block would multiply it). Warp decode:
wt = warp>>2 owns rows [wt·16, +16); in the QK phase kr = warp&3 owns
keys [kr·16, +16) via TWO mma n-windows (nh 0/1) of 8; in the PV phase
the same kr owns dims [kr·32, +32) and accumulates ALL 64 keys of the
tile in its own registers (accumulators never split across warps — the
multi-head-cross-attention KTILE=64 lesson). K and V tiles share one
smem buffer (QK consumes K, syncthreads, PV stages V transposed into
the same storage); the score tile is updated in place (thread-per-row
softmax pass overwrites scores with exp weights). smem: 82,688 B opt-in.

**Accuracy (tolerance gate FIRST).** Harness bar 1e-4 + 1e-4·|ref|
against a double reference. Host probe (/tmp/sta21/probe_tol2.cpp) at
the harness input scales: plain tf32 QK at D=128 leaves worst raw score
error 4.1e-4 (sc=1) / 1.4e-2 (sc=6) after the 1/√D scale — over the
bar before the softmax acts. 3xTF32 split-precision (hi = tf32(x),
lo = x − hi; C = Ah·Bh + Ah·Bl + Al·Bh) measures 4.9e-8 / 2.3e-6 —
3-4 orders under it. PV uses the same split on (weights, V). Shipped
kernel probes: chain tree worst 8.3e-8; random trees, multi-head,
T=96 two-row-blocks, T=128 max-mask, sc=6 big-scores all 0 bad cells
(/tmp/sta21/probe_kernel*.cu). Falls back to the shipped CUDA-core
kernels for D≠128, T<32, or T>128.

## Development with failures (probe-caught)

1. **Missing n-fragment loop in the QK phase** — the first cut gave
   each warp 16 keys but issued only ONE 8-key mma n-window; half the
   score tile was never written (stale smem) and the other half was
   masked wrong. Signature: standalone probe (P=64 chain tree) errors
   ~1.9e-1 at every node. Fix: nh loop {0,1} on the B-fragment row
   base AND the score-store column decode. **Scaling a validated warp
   geometry to a wider tile means counting the mma n-windows, not just
   re-deriving lane math.**
2. **The ctx/tree boundary tile straddle** — with a unified key index
   over N = P + T, a 64-key tile can span the boundary (e.g. P=65:
   tile 1 held 1 context key + 63 tree keys). The per-tile `tree_tile`
   flag staged all 64 rows from K_cache — tree keys read from the wrong
   tensor, plus OOB reads past P. Probe: P=65 failed with 3068/3072
   cells bad while every aligned shape passed. Fix: split the loop into
   a context-key phase then a tree-key phase so no tile straddles;
   per-phase bounds mask the tails to −inf. **A per-tile source flag is
   only sound when tiles cannot straddle a source boundary — probe the
   boundary value (P ≡ 1 mod 64), not just aligned shapes.**
3. **Mask indexed by tile row, not node** (caught while diagnosing #1):
   `mask[2*row0 + 2*row]` is wrong arithmetic; the mask is indexed by
   NODE = row0 + row. Same class as the gpt2-block Q-staging crash:
   global indices derived from smem-local fragments must be re-derived
   from the GLOBAL row, never spliced.

## Verification

- `harness/specs/speculative-tree-attention.cu`: all 10 cases PASS
  (statement example, min, chain, roots, neg-v, big-scores ±6, wide,
  deep D=64, D=256 bucket, perf shape through the tensor path).
  3 consecutive identical runs — no race.
- Standalone probes: chain tree, partial ctx tile (P=65), two row
  blocks (T=96), random tree H=4, sc=6, T=32 gate boundary, T=128
  mask edge — 0 bad cells against the double reference everywhere.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK (sm_90/
  sm_100 run the CUDA-core kernels for every shape — tf32 mma.sync is
  sm_121-only, the family's established split).
- `tests/run_exercise.sh`: cuda PASS, triton PASS, pytorch PASS
  (mojo: pre-existing platform gap — /tmp/p2env/bin/mojo absent, same
  as every round-19/20 problem).

## Benchmarks (GB10, sm_121)

`bench.cu` at P=8192, T=64, H=32, D=128, best of 5, under flock:

| variant | time | throughput |
|---|---|---|
| warp-per-row shared-tile ctx + masked chain (round 10) | 18.07 ms | 0.24 TFLOPS, 15 GB/s |
| 3xTF32 tensor flash, tree = masked key tile | **2.508 ms** | 1.73 TFLOPS, 108 GB/s |

−86.1%. Effective KV traffic 108 GB/s — the kernel is now staging/
softmax-bound, not at the ~273 GB/s DRAM roof. Identified next lever
(not taken): the thread-per-row softmax scan (64 of 512 threads active,
two 64-col passes per tile) is roughly half the loop time; an 8-lane
split with cross-octet smem reduction would target ~1.5 ms, at
nontrivial reduction-correctness risk.

## Teaching pass

- **"Masked extra keys" generalizes to arbitrary key sets** — an
  ancestor bitmask is the same mechanism as a causal mask: build the
  mask as data (prepass), keep the GEMM/softmax machinery uniform, and
  let −inf → exp(0) do the exclusion. The tree needed no special code.
- **When every row shares most of its key set, that shared set is a
  GEMM** — the per-row structure (ancestors) is O(T²) noise next to
  the O(T·P·D) shared part. Look for the shared set before inheriting
  a warp-per-row design.
- **Probe the boundary value of every tile loop** — aligned shapes
  passing while P ≡ 1 (mod KTILE) fails is the signature of a
  straddling-tile bug; it survived two "all edge shapes pass" probes
  until the boundary itself was probed.
