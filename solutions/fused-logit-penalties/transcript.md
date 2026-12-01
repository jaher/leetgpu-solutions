# Fused Logit Penalties — transcript

## Goal
Per-request repetition / frequency / presence penalties over a B×V fp32 logit matrix
(B=256, V=128,256 at the perf shape). Histories: prompt_tokens (P=1024) and
output_tokens (G=512) per request, `-1` = padding. Repetition is multiplicative and
sign-asymmetric (divide positive, multiply non-positive) over the prompt∪generated
seen-set; frequency (`-f·count`) and presence (`-p` if count>0) key off generated counts
only. Penalties apply in that order. Leave `logits` unmodified.

## Design (shipped)
Two passes with a packed B×V int scratch (bit 30 = seen, low 30 bits = generated count —
one memset serves both):

1. **count** — grid `(ceil(max(P,G)/256), B)`: one thread per history slot; output tokens
   do `atomicAdd(1)` + `atomicOr(SEEN)`, prompt tokens `atomicOr(SEEN)`. ≤ 393k atomics
   at the perf shape — negligible against the logit stream.
2. **apply** — one thread per (b, v), float4 when V % 4 == 0 (128256 % 4 = 0 ✓, scalar
   fallback otherwise): `z = logits; if seen: z = z>0 ? z/r : z*r; if cnt: z -= f·cnt,
   z -= p; output = z`.

Scratch is cached across calls in a static (grown on demand) — `cudaMalloc`/`cudaFree`
per call cost ms-scale on GB10 and were the difference between 8.7 ms and 2.6 ms.

## Development (failures and fixes)
- **Zero grid when P > G.** The first launch computed
  `dim3 grid((P > G ? P : G + threads - 1) / threads, B)` — the round-up was inside the
  G branch only, so any case with P > G launched the count kernel with **0 blocks**:
  scratch stayed zero, nothing was seen, and the output was the raw logits. Caught by the
  pad-ends case (P=6 > G=5): the first mismatch was a slot whose raw logit shipped
  unpenalized (`got 48.6 want 24.3`). Fix: round up `max(P, G)`.
- **Per-call allocation overhead.** The first timed version allocated and freed the
  134 MB scratch inside every `solve` call: 8.7 ms at the perf shape (~30 GB/s effective
  on a 263 MB stream — far under the 230 GB/s peak). Cached static scratch +
  `cudaMemsetAsync`: **2.60 ms**.
- Dead `v` variable in the scalar kernel removed (build warning).

## Verification
- `./harness/test.sh fused-logit-penalties` → **PASS**: the statement's worked example
  (hand-computed, covers negative-logit multiply, positive-logit divide + both additive
  penalties, `r=1.0` no-op), all-padding identity, heavy-repeat (prompt covers all V,
  one generated token repeated G times → max count), pad-at-both-ends with V=33 (scalar
  path), realistic B=8 V=128256 P=1024 G=512 (float4 path). Tolerance 1e-5 (float order
  of the multiplicative/additive mix).
- Multi-arch: compiles sm_90a/sm_100a/sm_121 (arch-neutral: scatter-atomics + streaming
  elementwise — no tensor-core or cp.async path applies).

## Benchmarks (GB10, 2026-11-29, B=256 V=128256 P=1024 G=512, best of 5)
- first version (per-call cudaMalloc/cudaFree + custom zero kernel): **8.70 ms**
- cached scratch + cudaMemsetAsync (shipped): **2.60 ms** — **3.3x**; 400 MB total
  traffic (134 MB memset write + 134 MB scratch read + 134 MB logits read + 134 MB
  output write... 402 MB counted once each) ≈ 154 GB/s effective.
- **Checklist**: coalescing ✓ (float4 apply, contiguous scatter); vectorized I/O ✓
  (float4 logits/scratch/output when V%4==0, scalar fallback documented); atomics ✓
  (packed seen+count in one int, one memset); smem/tencore/pipelining — NA (no reuse
  window: each logit element is read once, written once; the only shared state is the
  scratch built by atomics).

## Teaching pass
- Packing two per-vocabulary-slot fields (seen flag + count) into one int lets one
  memset initialize both and halves the scratch traffic; `atomicAdd` and `atomicOr`
  compose on the same address without ordering hazards because they touch disjoint bits.
- The pass structure follows the data-size asymmetry the statement calls out: histories
  are tiny (P+G ≪ V), so scatter-then-stream beats any per-vocabulary-entry history
  scan by orders of magnitude.
- Grid-dim arithmetic is where zero-block launches hide: every dimension of every
  `dim3` needs its own round-up, and `max(a,b)` needs the round-up applied *after* the
  max — a ternary with round-up in one branch compiles fine and silently launches
  nothing.

## T59 round (2026-12-01, bulk+tail vectorization sweep)

Evaluated for bulk+tail; landed as an ALIGNMENT FALLBACK with the
rationale recorded in the source: the float4 apply kernel addresses rows
flat as logits + (b*v4 + v/4)*4, which equals b*V + v only when V % 4 == 0;
for ragged V every row base b*V is itself misaligned, so float4 row groups
would fault. V % 4 != 0 keeps the scalar apply kernel (same class as a
misaligned-range subarray sum); the perf shape V=128256 always takes the
float4 path. Harness PASS.
