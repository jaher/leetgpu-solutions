# paged-chunked-prefill-attention — transcript

## Goal

LeetGPU #145 (hard). Attention for a chunked-prefill serving batch over a
paged KV cache with GQA: mixed sequences (decode q_len=1, fresh prompts,
continued chunks) share one block pool located through `block_table`;
query token i of sequence s sits at position p_i = L−n+i and attends
causally to tokens 0..p_i; query head h maps to KV head h/(Hq/Hkv).
Traps: scattered physical blocks (contiguous reads fail), padding
table entries, garbage 9s in unused slots, scores ±100 (max-sub
mandatory), GQA head mapping (h//group, not h%Hkv). Perf shape: 32
seqs (4 prefill chunks + 28 decodes), total_q=2076, Hq=32, Hkv=8
(group 4), d=128, bs=16.

## Design

Flash kernel family (#53/#147/#148 structure) with a GQA-sharing
staging twist:

- **`pp_kernel<D>` (solo fallback)** — one warp per (query token,
  query head), grid (total_q, Hq): stages its sequence's KV tiles
  (never crossing a physical block boundary — `tn = min(p−t0+1,
  bs−slot0, 32)`), two-pass online softmax with per-tile score caching
  in smem (the exp pass reads pass-1's scores instead of recomputing
  the dot).
- **`pp_kernel8<D, G>` (GQA-shared, G = group ∈ {2, 4, 8})** — block
  per (token, KV head) with G warps = the G query heads of one GQA
  group: the KV tile is staged ONCE cooperatively by all G·32 threads
  and consumed by G warps, each with its own query row. K/V traffic
  drops G-fold; scores live in per-warp slots `s_sc[r·G + warp]`.
- Sequence lookup for a packed row = linear scan of cu_seqlens (≤ 65
  entries); per-tile block_table lookup (`tok/bs` → physical block).

## Development with failures

1. **First cut ran at 1280 ms** — correct but 25× off: warp-per-head
   staging re-read K/V 8× (Hq/Hkv = 4... 32 query heads × each staging
   its own tiles) and the two-pass softmax recomputed every score dot.
2. **Score caching halved the dots (1280 → 1110 ms)**; the GQA-shared
   kernel then had a **write/read stride mismatch**: pass 1 wrote
   `s_sc[r·G + warp]` but pass 2 read `s_sc[r·PP_W8 + warp]` (leftover
   stride 8 from the first draft) — warp 1's rows read never-written
   slots (0). Signature: the statement example failed with one e-value
   = exp(−1.414) = 0.243 — a score of exactly 0 for a row whose true
   score was 1.414. **When generalizing a constant to a template
   parameter, grep for every use of the old constant — stale strides
   are silent wrong-index bugs, not compile errors.**
3. After the stride fix: **167 ms (6.6× over the first cut)**. The
   dead `if (false)` dispatch block with stale single-template calls
   was deleted (compile caught the template-arity mismatch).

## Verification

- `harness/specs/paged-chunked-prefill-attention.cu`: statement example
  (hand-checked [1.5,1.5; 1.5,1.5] / [2,2; 1.6626,1.6626] with the
  9-filled garbage slots), minimum decode (bs=1), fresh prompt (missing
  causal mask caught), pure decode GQA group-4 with partial trailing
  blocks, chunk-after-long-prefix (position mapping), zero-Q with 9s
  (padding ignored), big scores (q_scale=20 → ±100, MQA), MHA non-pow2
  bs=64, mixed vLLM-style batch, perf shape — sampled (token, head)
  pairs with FULL causal prefix walks through the paged layout against
  a CPU double reference. All 10 cases PASS.
- `harness/multiarch.sh`: sm_90a / sm_100a / sm_121 all OK.
- Full suite green before commit.

## Benchmarks (GB10, sm_121)

`bench.cu` at the platform perf shape, best of 5:

| variant | time | throughput |
|---|---|---|
| warp-per-head, recompute scores | 1280.1 ms | 0.05 TFLOPS |
| + per-tile score caching | 1110.6 ms | 0.06 |
| + GQA-shared staging (shipped) | **167.1 ms** | 0.39 TFLOPS |

The shipped split: shared kernel for group ∈ {2,4,8} (the perf shape's
group 4 → 4× less K/V traffic), solo kernel otherwise. Remaining
headroom: splitting each prefill chunk's context across blocks
(flash-decoding partials) — the causal p_i varies per token in a chunk,
so the merge needs per-token (m, L, acc) states; deferred.

## Teaching pass

- **GQA's whole point is KV reuse — stage the shared tile once per
  group.** A warp-per-(token, head) kernel re-reads each KV head's
  tiles Hq/Hkv times; a block per (token, KV head) with one warp per
  query head stages once and consumes G times. The 4× traffic cut was
  worth 6.6× wall time.
- **Cache per-tile scores between the max pass and the exp pass** — the
  two-pass online softmax computes each dot twice otherwise. smem is
  cheap; the score dots are not.
- **Generalizing a #define to a template parameter requires auditing
  every use** (the PP_W8 → G stride mismatch). The compiler can't catch
  a wrong runtime index — only the statement's example (a score that
  decoded as exactly 0) could.
- **The paged cache's traps are all address-translation bugs**: block
  scatter, padding table entries, garbage in unused slots, tiles that
  never cross block boundaries. A tile-crossing bug would read the
  WRONG physical block's data — plausible values, silent corruption;
  the zero-Q-with-9s case makes any such read scream.

## Round-18 tensorization attempt (2026-12-07, adjudicated NO-GO-for-now)

Attempted a 3xTF32 WMMA tensor path for the prefill chunks (PROBLEM.md
forbids plain TF32/FP16 Q*K; 3xTF32 is the sanctioned fallback). The
16x16 score tile was validated EXACT in isolation (worst 0.000000 vs a
double-precision reference — the split-precision A/B layouts from
matrix-multiplication transfer cleanly). The full kernel (paged staging +
online softmax in fragment layout + fp32 PV) reached 1.76x the tolerance
after fixing: the C-fragment key/row mapping (keys live in the (lane&3)*2
slots), the A/B k-stride (t and t+4), an sL rescale race (32-lane RMW),
an sAcc init stride bug, a missing >48 KB smem opt-in (silent launch
failure — the kernel was never running), and the PV key/column pairing.
The residual 1.76x error is in the cross-lane online-softmax state
distribution. Reverted to the shipped kernel (harness PASS, 170.3-171.0
ms re-confirmed). The tensor path stays a documented next step; the
debugging scaffolding (mma layout probes in /tmp/mmwork/) is the
starting point.
