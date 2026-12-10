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

## Round-22 fp16x2 tensor path (2026-12-10, SHIPPED — 169.9 -> 30.6 ms)

The round-18 NO-GO was adjudicated on PRECISION (1.76x tol) — round 22
reopened it with the two mandated probes first.

**Microbench (fp16 vs tf32 mma rate, m16n8 tile at D=128):**
3xTF32 (m16n8k8, 3 passes) 0.95 TF useful; fp16x2 Ozaki-2 (m16n8k16,
3 passes) 4.92 TF useful; fp16 1-pass ceiling 14.2 TF; the shipped fp32
FMA score dot 18.3 TF useful. So the fp16 mma is 5.2x the tf32 mma but
still SLOWER than the CUDA-core dot — the mma rate alone can never win.
The win mechanism is elsewhere: the shipped kernel stages each query
token's whole causal prefix per (token, kv-head) = 17.2 GB of KV
traffic at the perf shape; a 16-row mma tile stages each page once per
16 rows (~1.1 GB), and the QK dot then has to be cheap enough to fit
one block — which the mma provides.

**Error gate (spec's own distribution, q_scale=20, D=128, fp64 ref):**
raw score error: 3xTF32 8.5e-5, fp16x2 4.8e-5 (post-scale). End-to-end
attention output at L=4096: worst err/tol = 0.013 (3xTF32) / 0.009
(fp16x2) — both ~75-110x under the 1e-3+1e-3 bar. fp16x2 chosen (more
accurate AND 5.2x faster than 3xTF32).

**The round-18 residual 1.76x, solved:** the online-softmax state was
cross-lane WRONG in two places, both found with a from-scratch
end-to-end probe (/tmp/r22/out_err_probe.cu) instead of the score-tile
probe: (1) per-row weight-sum L_run is QUAD-PARTIAL (each lane saw only
its 4 of 16 keys) and needs a quad xor1/xor2 SUM reduction at the end —
the round-18 code normalized by the partial sum; (2) the PV needs the
full 16-key weight row per output column, which no single lane holds —
stage the 16x16 weight matrix P to (per-warp!) smem and do PV as fp32
FMA over the staged V page. With both, the probe went from err/tol ~660
to 0.009.

**Integration bugs caught by the harness (all silent-wrong-class):**
- the >48KB smem opt-in over-requested (200KB > the 99KB sm_121 device
  cap) -> cudaFuncSetAttribute returns "invalid argument" unchecked ->
  the launch silently no-ops, all prefill rows unwritten (777s). Fix:
  request the exact dynamic size.
- P in static __shared__ (per-warp 16x16 tiles) dropped occupancy to
  0 blocks/SM. Fix: P into the dynamic allocation.
- Q staging loop `for (idx=threadIdx.x; idx<QR*D; idx+=G*32)` wrote
  only the warp's own 32-thread residue class — 1/G of each head slice
  (the single-warp probe couldn't catch it). Fix: cooperative loop over
  all G slices with the source head = g*G + slice.

Decode rows (q_len=1) stay on the shipped GEMV kernel via a compacted
row list (they are 0.63 GB staging-bound; tensor cores cannot help).
Non-qualifying shapes fall back to the shipped kernels.

**Bench (GB10, sm_121, best of 5):** baseline re-measured 169.862 ms;
tensor path 30.592-30.904 ms across repeated runs = **-82.0%** (5.5x,
0.39 -> 2.15 TFLOPS). Harness 10/10 PASS incl. perf-shape; multiarch
OK (sm90/100 take the unchanged shipped path); triton/pytorch PASS
(mojo: pre-existing platform gap, fails on the unmodified baseline too).

**Teaching pass:**
- The mma-rate microbench can DISQUALIFY the obvious mechanism (tensor
  beats CUDA cores) and still leave the win alive: the real mechanism
  was 16x less KV staging, which only a 16-row tile makes possible.
- An error probe must be END-TO-END (scores -> softmax -> PV -> output)
  on the spec's own input distribution; the isolated score-tile probe
  that round 18 validated (exact!) says nothing about the softmax state
  plumbing where the actual failure lived.
- Shared-memory opt-ins are silent-failure traps: an over-request
  fails the attribute call, the launch "succeeds", and the kernel never
  runs. Check the attribute return or request the exact size.
- Every cooperative staging loop must be audited for residue-class
  coverage when G changes (the Q staging bug was invisible at G=1).
