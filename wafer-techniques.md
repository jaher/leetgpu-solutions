# Wafer Techniques — GPU techniques missing from the LeetGPU docs

Source: wafer-ai/gpu-perf-engineering-resources README (read in full, Nov 29, 2026),
cross-checked against the four existing technique docs:

- `GPU_TECHNIQUES.md` — G01–G83
- `OPTIMIZATION_TRICKS.md` — T01–T50
- `modular-blog-techniques.md` — M01–M27
- `cuda-for-llms-techniques.md` — 117 entries (§1.1–§12 + §13 gap list)

Dedupe rule: a technique counts as covered if ANY of the four docs describes it,
even under a different name. Borderline overlaps are marked explicitly
("partially covered by X — this adds Y"). Full per-entry coverage index:
`coverage-index-wafer.md` (277 entries, built for this digest).

Result: **12 new techniques (W01–W12)**. The big-ticket Wafer items are already
covered — Stream-K (G59), split-K (G58), decoupled look-back scan (G62),
persistent kernels (G22), PDL (G52), TMA multicast (G51), tcgen05+TMEM
(G38/T11), warp specialization (T04), roofline (G78), FA4 softmax tricks
(book §1.8), AWQ/GPTQ (book §8.10/§8.11) — see "Checked, already covered"
below. What is genuinely new is mostly numerics/determinism, KV-cache
quantization, and sparse attention.

## Per-arch key (same as the G-doc)

- **sm_90 (Hopper, H100/H200):** wgmma + TMA v1 + clusters + TMA multicast, no TMEM.
- **sm_100 (Blackwell datacenter, B200):** tcgen05 + TMEM (256 KB/SM) + TMA v2
  + 2-SM MMA + clusters + CLC. Native FP4.
- **sm_121 (Blackwell consumer, GB10 in the DGX Spark):** `mma.sync`/supermma
  only — NO wgmma, NO tcgen05, NO TMEM, NO clusters/DSMEM, NO TMA
  multicast. TMA itself works (no multicast). 128 KB smem, 4 tensor
  cores/SM (192 total), L2 24 MB + 16 MB system-level cache.
- B200 L2 size is disputed between sources (126 MB vs 192 MB) — neither
  figure is asserted here.

---

## Numerics and determinism

### W01 — Batch-invariant kernels: fixed reduction order per element

- **What:** Make every kernel's numerics independent of the batch size (and of
  how a request is sliced up by the engine). The root cause of LLM inference
  nondeterminism is not run-to-run kernel nondeterminism — the forward pass
  is run-to-run deterministic — it is that matmul/RMSNorm/attention kernels
  change their reduction strategy (and therefore their floating-point
  rounding order) when the batch size changes. Fix: a *data-parallel*
  strategy that keeps each element's whole reduction inside one CTA (one
  row per CTA for RMSNorm; one output tile per CTA for matmul; parallelize
  only along Q for attention), one fixed kernel configuration for all
  shapes (no switching tile size / tensor-core instruction / split factor
  by shape), and a deterministic combine for any split reduction
  (fixed-order tree reduction, or semaphore-ordered accumulation where each
  CTA accumulates in a fixed turn). Never let the batch size, the number of
  query tokens being processed, or the KV-cache fill level change the
  reduction order for a given output element. Concretely for attention:
  update the KV cache and page table *before* the attention kernel so keys
  and values are always laid out the same way regardless of how many tokens
  are being processed — never reduce over cached K/V separately from
  current K/V, because the block-boundary split changes with the cache fill
  and changes the reduction order.
- **When:** any kernel whose outputs must be bit-identical across batch
  sizes or chunkings — in LeetGPU terms, split-K GEMMs, split-KV / Flash
  Decoding attention, and any reduction whose result feeds a
  tolerance-tight comparison. Also the correctness story for W02.
- **Does not apply:** when the harness tolerance (1e-5) already absorbs the
  variation and the extra parallelism is worth more than bitwise stability
  — determinism costs performance (see Impact). Never chase it for a
  kernel whose inputs are already batch-size-independent.
- **CUDA translation:** one `__launch_bounds__` config for all shapes; no
  shape-dependent `split_k` or tile-size switch; split reductions write
  partials to a workspace and combine in a fixed-order tree (or a
  semaphore chain: each CTA spins on a flag until its turn, then adds —
  the TMA blog's "semaphore" strategy); attention kernels take the full
  KV span in fixed-size blocks from a single consistent layout, never a
  cached-vs-current split. Watch out: the tensor-core instruction itself
  has an internal reduction order — switching `mma.sync` shape by batch
  size (or dropping to non-tensor-core at batch 1) breaks invariance.
  Stream-K is the worst offender here: it is not even
  batch-*position*-invariant, because different output tiles split K
  differently.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Pure scheduling/numerics
  discipline; atomics, semaphores and tree reductions exist on all three.
  (Multi-GPU note: NVLink-Sharp in-switch reductions are deterministic on
  Blackwell and on Hopper with CUDA 12.8+ — irrelevant to single-GPU
  LeetGPU.)
- **Impact:** the TMA blog's batch-invariant matmul loses ~20% vs cuBLAS
  with a single fixed config (unoptimized Triton, no TMA); their
  deterministic vLLM ran 1000 Qwen3-8B sequences in 55 s vs 26 s default,
  42 s with an improved attention kernel. Cost is real but not
  disastrous — and 1000/1000 greedy completions became identical, vs 80
  distinct completions without it.
- **Source:** Horace He / Thinking Machines Lab, "Defeating Nondeterminism
  in LLM Inference", Sep 2025,
  https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
- **Coverage:** NEW. The docs mention determinism only as one-line
  pitfalls (T-doc split-K entry: "deterministic reduction (fixed order)
  if bit-exact reproducibility is needed"; atomics entry: "FP32 atomicAdd
  is non-deterministic in low bits"). No doc develops batch invariance as
  a technique.

### W02 — Fixed-split-size split-KV (deterministic FlashDecoding)

- **What:** The split-KV fix for decode attention. When query length is
  tiny (decode), the only way to saturate the GPU is to split along the KV
  (reduction) dimension. The usual approach — fix the *number* of splits
  and divide KV evenly (e.g. 1000 tokens / 4 splits = 250 each) — makes
  the reduction order depend on how many query tokens are being processed,
  breaking batch invariance. Instead fix the *size* of each split and let
  the number of splits vary: 1000 tokens becomes three fixed 256-token
  splits plus one 232-token tail. Every token is then always reduced in
  the same fixed-size blocks in the same order, whatever the batch or
  chunking. This is the same "fix the chunk, not the count" idea applied
  to the KV dimension; it is what makes split-KV compatible with W01.
  (FlashInfer's "balanced scheduling" — pick the largest split size that
  still saturates the GPU — is the non-invariant version of this; see W09.)
- **When:** decode attention / split-KV attention reduction with long KV
  and small query length — exactly LeetGPU #141 flash-decoding-attention
  and split-kv-attention-reduction. Any kernel that splits a reduction to
  fill the GPU at small batch.
- **Does not apply:** prefill / large-query attention where parallelizing
  along Q already saturates the GPU; short KV where one CTA per query
  row is enough; problems where 1e-5 tolerance makes the variation
  invisible and the even split is faster.
- **CUDA translation:** `split_len = 256` (tunable, fixed at compile
  time); `num_splits = ceil(kv_len / split_len)`; each split computes a
  partial (online-softmax state: running max + sum + partial output) in
  fixed-size blocks; a fixed-order combine (split 0, then 1, then 2…)
  rescaled by the online-softmax rule. The tail split is the only
  variable-size piece and it is always last. Never compute
  `split_len = kv_len / num_splits`.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. No arch-specific
  instruction; on sm_100 the partials can sit in TMEM, on sm_90/sm_121
  in registers/smem.
- **Impact:** no isolated measurement in the source — it is part of the
  deterministic stack whose cost is in W01. The cost vs even splitting
  is one partial-sized tail split plus a fixed-order combine.
- **Source:** same TMA blog as W01 (Fixed Size Split-KV Strategy section).
- **Coverage:** NEW. No doc mentions fixed-split-size splitting; the
  docs' split-K entries (G58, T-doc) fix the split *count*.

---

## Quantization

### W03 — KIVI: asymmetric KV-cache quantization (keys per-channel, values per-token)

- **What:** Quantize the KV cache asymmetrically because keys and values
  have different element distributions: **keys per-channel** (group
  elements along the channel dimension and quantize them together — key
  outliers live in fixed channels) and **values per-token** (quantize each
  token's value vector together — value outliers live in fixed tokens).
  The two directions need different groupings, and getting them backwards
  destroys accuracy. KIVI does this tuning-free at 2 bits: keys grouped
  along channels, values grouped along tokens, with the residual (most
  recent) tokens kept in full precision and quantized in blocks as they
  accumulate.
- **When:** any KV-cache attention kernel where the cache dominates memory
  traffic — LeetGPU int8-kv-cache-attention, paged-attention,
  paged-chunked-prefill-attention, and any decode kernel that streams K/V
  from HBM. The asymmetry is the point: it is what makes 2-bit KV
  usable at all.
- **Does not apply:** prefill attention where K/V are computed fresh and
  the cache is not the bottleneck; tiny KV spans where quantization
  overhead exceeds the traffic saved; any kernel where the spec fixes the
  KV dtype.
- **CUDA translation:** store K transposed (channel-major) so a
  per-channel group is contiguous; store V token-major so a per-token
  group is contiguous. Pack 2-bit values (16 per 32-bit word) with shifts
  and ORs; dequantize on the fly in the attention kernel with a per-group
  scale + zero-point (vectorized 128-bit loads of the packed words, LUT
  or shift-based unpack in registers). Keep a small full-precision
  residual tail (e.g. last 32 tokens) and quantize it in blocks — the
  residual is what preserves accuracy.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Layout + packing only; no
  tensor-core dependence. On sm_121 the packed loads still vectorize
  (128-bit).
- **Impact:** 2.6× less peak memory (including model weights), up to 4×
  larger batch size, 2.35–3.47× throughput on real LLM inference
  workloads (KIVI paper, LLaMA-2/Falcon/Mistral, near-identical quality).
- **Source:** Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit
  Quantization for KV Cache", ICML 2024,
  https://proceedings.mlr.press/v235/liu24bz.html
- **Coverage:** NEW. The book's KV-cache entry (§2.14) covers per-token
  activation quantization with an atomicMax scale trick, not the K/V
  asymmetry; no doc mentions per-channel keys / per-token values.

### W04 — QuaRot: Hadamard-rotation outlier removal + online Walsh–Hadamard transform

- **What:** Remove activation outliers by *rotating* the network instead
  of by clipping or mixed precision. A randomized Hadamard matrix Q is
  orthogonal with ±1 entries, so multiplying a weight matrix by Q and the
  next by Qᵀ leaves the network's output mathematically unchanged
  (computational invariance) while spreading outlier channels evenly
  across all channels — after rotation there are no outlier features left
  to break quantization. The rotations are fused into the weights offline
  wherever possible (input matrices pre-multiplied by Qᵀ, output matrices
  by Q); where they cannot be fused — the attention module's keys and
  values, post-RoPE — an *online* Hadamard transform is applied in the
  kernel. The Walsh–Hadamard transform is O(d log d) with only adds and
  subtracts (butterfly network), so the online cost is small. Result:
  weights, activations and KV cache all quantize to 4 bits with
  round-to-nearest, no channels kept in higher precision.
- **When:** any low-precision GEMM/attention kernel where activation or KV
  outliers force mixed precision or a wide scale — LeetGPU fp4-matmul,
  fp8-block-scaled-gemm, int8-kv-cache-attention, weight-dequantization.
  The online-WHT half is the kernel technique; the offline fusion half is
  a weight-preprocessing step the kernel must match (the kernel has to
  know the weights it receives are already rotated).
- **Does not apply:** kernels whose inputs are already outlier-free (most
  non-LLM LeetGPU problems); FP16/BF16 kernels where quantization is not
  on the table; tiny head dims where the WHT butterfly costs more than
  the quantization saves.
- **CUDA translation:** offline — fold Q into the weights (host-side
  preprocessing, or a setup kernel). Online — a WHT butterfly over the
  head dim: log2(d) stages of add/subtract pairs, done with warp
  shuffles for d ≤ 32 and shared memory for larger d; for K/V, apply the
  transform after RoPE, before quantization, in the same kernel that
  writes the KV cache. Fast Hadamard Transform, not a dense matmul by Q.
  Related: FA3's "incoherent processing" for FP8 attention is the same
  idea (Hadamard rotation before FP8 tensor cores) — see "Checked,
  already covered".
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. The WHT is plain FP
  add/subtract — no tensor cores, no TMA, no arch-specific instruction.
- **Impact:** up to 3.33× prefill speedup (batch 64, seq 2048) and 3.89×
  decode memory saving on LLaMA2-70B, ≤0.47 WikiText-2 perplexity loss,
  99% of zero-shot performance retained (QuaRot paper); 6- and 8-bit
  versions are lossless with round-to-nearest.
- **Source:** Ashkboos et al., "QuaRot: Outlier-Free 4-Bit Inference in
  Rotated LLMs", NeurIPS 2024, arXiv:2404.00456
- **Coverage:** BORDERLINE — partially covered by book §5.14, which
  mentions Hadamard rotations in one phrase ("outlier handling (e.g.
  Hadamard rotations)") with no mechanism. This adds the mechanism:
  computational invariance + offline fusion + the online WHT kernel
  pattern.

### W05 — FP8 stochastic rounding on the quantizing cast

- **What:** When casting FP32 accumulations (or FP32 weights/activations)
  down to FP8, round *stochastically* instead of round-to-nearest: add a
  uniform random value in [0, 1 ulp) before truncating, so each value
  rounds up with probability proportional to its distance to the next
  representable value. The rounding error becomes zero-mean noise instead
  of a systematic bias, which preserves accuracy in FP8 GEMMs where
  round-to-nearest's deterministic bias accumulates across the K
  dimension. DeepGEMM ships FP8 stochastic rounding as a GEMM option.
- **When:** FP8 GEMM / FP8 attention kernels where the cast is the
  accuracy limiter — LeetGPU fp8-block-scaled-gemm, any FP8 tensor-core
  path with a long K reduction. Worth trying when round-to-nearest FP8
  fails the tolerance but the FP8 tensor-core speedup is needed.
- **Does not apply:** when the spec fixes round-to-nearest; BF16/FP16
  casts where the mantissa is wide enough that rounding bias is
  negligible; tiny K where bias cannot accumulate.
- **CUDA translation:** generate uniform noise per element from a cheap
  PRNG (philox / LFSR in registers, one state per thread, advanced per
  element) or from a pre-generated noise buffer; `fp8 = trunc(fp32 +
  noise * ulp)` — equivalently, add the random bits to the low mantissa
  bits and let the carry do the rounding. Keep the noise source
  deterministic per run if the harness needs reproducibility (fixed seed).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Elementwise arithmetic;
  no arch-specific instruction.
- **Impact:** unverified — the Wafer source (DeepGEMM README) lists "FP8
  stochastic rounding & bias support" with no mechanism detail and no
  numbers. The zero-mean-error argument is the standard justification;
  measure it on the box before claiming a win.
- **Source:** DeepGEMM (deepseek-ai/DeepGEMM),
  https://github.com/deepseek-ai/DeepGEMM (News, 2026-11-26 entry)
- **Coverage:** NEW. No doc mentions stochastic rounding.

---

## Sparse attention

### W06 — MInference: dynamic sparse attention patterns (A-shape / Vertical-Slash / Block-Sparse)

- **What:** Long-context attention matrices are not uniformly dense —
  they show one of three patterns per head: **A-shape** (dense diagonal
  band + a few global sink columns), **Vertical-Slash** (a few vertical
  columns + a diagonal slash), or **Block-Sparse** (a few dense blocks).
  MInference picks the best pattern per attention head *offline*
  (calibration on sample prompts), then at inference builds the sparse
  index for that pattern *dynamically* and runs a block-sparse attention
  kernel over only the selected blocks. No retraining, no fine-tuning —
  it applies to existing models. The kernel technique is the combination:
  per-head pattern selection + runtime sparse-index construction + a
  block-sparse FlashAttention over the selected set.
- **When:** long-context prefill / long-sequence attention where the
  score matrix is mostly empty — LeetGPU block-sparse-kv-selection (#119)
  and any sparse-attention variant. The A-shape pattern alone covers
  most heads in practice (local window + sinks).
- **Does not apply:** short sequences where the dense matrix is small
  enough that sparse indexing costs more than it saves; heads whose
  pattern is genuinely dense (the calibration step will tell you — keep
  those dense); decode with query length 1, where the per-query sparse
  index build dominates.
- **CUDA translation:** offline — calibrate per head (which pattern,
  which columns/blocks) on a few prompts and store a per-head pattern
  ID. Runtime — build a block index list (array of (row-block,
  col-block) pairs) in a small kernel, then run the block-sparse
  attention kernel over that list (one CTA per (query-block, selected
  KV-block-list) pair, online softmax across the selected blocks only).
  Block size should match the tensor-core tile per arch (128×64 on
  sm_90/sm_100, 64×128 on sm_121).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Pattern selection and index
  build are arch-independent; the sparse kernel is a block-sparse
  FlashAttention, which needs only the per-arch MMA path.
- **Impact:** up to 10× prefill latency reduction on an A100 while
  maintaining accuracy (MInference paper, LLaMA-3-1M / GLM4-1M / Yi-200K
  / Phi-3-128K / Qwen2-128K, InfiniteBench / RULER / PG-19 / Needle).
- **Source:** Jiang et al., "MInference 1.0: Accelerating Pre-filling
  for Long-Context LLMs via Dynamic Sparse Attention", arXiv:2407.02490
- **Coverage:** NEW. The book's §13 gap list explicitly names "sparse
  kernels" as not covered; no doc describes per-head sparse patterns.

### W07 — Native Sparse Attention (NSA): 3-branch hierarchical sparse attention

- **What:** A hardware-aligned sparse attention hierarchy with three
  branches computed together: (1) **compression** — coarse-grained
  summaries of token blocks (e.g. mean-pooled keys/values per block),
  giving global context cheaply; (2) **selection** — fine-grained
  top-k block selection by importance score, giving local precision
  where it matters; (3) **sliding window** — a dense local window for
  recency. The three branch outputs are combined with learned gates.
  The design is arithmetic-intensity-balanced: each branch is sized so
  its compute matches the hardware (block-granular selection aligns
  with tensor-core tiles; compression keeps the global branch cheap).
  Unlike MInference (W06), which picks *one* pattern per head, NSA
  runs all three branches for every head — it is natively trainable,
  not a post-hoc sparsity pattern.
- **When:** long-context attention where a single sparse pattern is not
  enough — the compression branch covers global context, selection
  covers the important blocks, the window covers recency. LeetGPU
  block-sparse-kv-selection (#119) is the closest existing challenge;
  NSA is the fuller design to evaluate against it.
- **Does not apply:** short sequences (dense attention is cheaper);
  kernels where the spec fixes the attention pattern; problems where
  the gating/combination math is not in the spec.
- **CUDA translation:** three sub-kernels (or one fused kernel with
  three phases): compress — one CTA per block, mean-pool K/V into a
  summary (a reduction); select — score blocks with a cheap proxy
  (e.g. compressed-key dot products), top-k per query block (small
  top-k, see T-doc top-k entries); sliding — ordinary dense
  FlashAttention over the last W tokens. Combine branch outputs with
  the gate weights. Keep block sizes tensor-core-aligned per arch.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. All three branches are
  ordinary tiled kernels; no arch-specific instruction.
- **Impact:** "substantial speedups over Full Attention on 64k-length
  sequences across decoding, forward propagation, and backward
  propagation" (NSA abstract — no single number given); the pretrained
  NSA model matches or exceeds full-attention models on general,
  long-context and instruction benchmarks.
- **Source:** Yuan et al., "Native Sparse Attention: Hardware-Aligned
  and Natively Trainable Sparse Attention", arXiv:2502.11089
- **Coverage:** NEW. No doc mentions NSA or a 3-branch sparse design.

### W08 — DeepSeek Sparse Attention (DSA): learned indexer + two-phase MQA scoring

- **What:** A lightweight *learned* indexer selects the top-k key-value
  entries for each query, instead of a hand-designed pattern (W06) or a
  fixed hierarchy (W07). The kernel shape is two-phase: (1) a cheap
  **scoring kernel** computes compressed logits for every (query, KV)
  pair with a multi-query-attention-style scoring pass — DeepGEMM's
  `fp8_fp4_mqa_logits` is the concrete form: for each token, iterate its
  KV span, compute `out = relu(q @ kv) * weights`, sum to a scalar per
  (query, KV) pair, output a compressed `[seq_len, max_seqlen_k]` logit
  matrix; (2) a **top-k select** picks the winners per query, then a
  sparse attention kernel runs over only the selected entries. The
  indexer itself is a small learned model; the kernel technique is the
  two-phase split (cheap scoring pass, then sparse attend) and the
  compressed-logit layout.
- **When:** long-context attention where the important KV entries are
  data-dependent and no fixed pattern (W06) captures them — the learned
  indexer earns its keep when selection quality dominates. LeetGPU
  block-sparse-kv-selection (#119) is the place to evaluate it.
- **Does not apply:** when a fixed pattern already captures the
  sparsity (W06 is cheaper — no learned model, no scoring pass); short
  sequences; kernels where the spec fixes the selection rule.
- **CUDA translation:** scoring kernel — one CTA per query (or per query
  block), stream KV in blocks, FP8 (or FP4 on sm_100) MMA for the
  q@kv product, ReLU + per-head weights, scalar-reduce to a logit;
  write the compressed logit row. Top-k — small per-row top-k over the
  logit row (bitonic or threshold-based, see T-doc top-k). Sparse attend
  — block-sparse FlashAttention over the selected indices. The
  DeepGEMM MQA kernel takes `(q_data, q_sf)` and `(kv_data, kv_sf)`
  tuples with packed UE8M0 scales on sm_100, plus `cu_seq_len_k_start /
  cu_seq_len_k_end` per query.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓ for the pattern; FP8
  scoring on all three via their tensor paths; FP4 scoring sm_100 only
  (native FP4). The indexer *training* is out of scope for a kernel
  digest.
- **Impact:** unverified beyond the mechanism — the V3.2 abstract names
  DSA as a key breakthrough ("a lightweight learned indexer selects the
  top-k key-value entries for each query") but gives no isolated kernel
  number; the scoring-kernel shape is verified from the DeepGEMM README.
- **Source:** DeepSeek-AI, "DeepSeek-V3.2", arXiv:2512.02556 (DSA
  section); DeepGEMM MQA scoring kernels,
  https://github.com/deepseek-ai/DeepGEMM
- **Coverage:** NEW. No doc mentions a learned indexer or a two-phase
  scoring-then-attend kernel.

---

## Attention engines and scheduling

### W09 — FlashInfer: block-sparse KV formats + CUDA-Graph-compatible load balancing

- **What:** Two kernel-level ideas from the FlashInfer attention engine.
  (1) **Block-sparse KV formats:** store the KV cache in a block-sparse
  format (and *composable* formats — different block sizes / layouts
  mixed per head or per sequence) so the attention kernel only touches
  the blocks that exist, with per-block metadata instead of a dense
  `[seq, heads, dim]` tensor. This is what makes paged / ragged KV
  cheap: the kernel's memory access follows the block list, not the
  logical sequence. (2) **Load-balanced scheduling that stays
  CUDA-Graph-compatible:** serving requests have wildly different KV
  lengths, so a naive schedule starves the GPU on short sequences and
  overloads it on long ones — but CUDA Graphs require a *static*
  configuration, so the schedule cannot adapt per launch. FlashInfer's
  answer is a load-balancing algorithm that adjusts the work
  distribution (how KV is split across CTAs) while keeping the launch
  configuration static — the same fixed grid, different internal split.
  The kernel technique is: balance by splitting KV, not by changing the
  launch.
- **When:** (1) any paged / ragged KV attention kernel — LeetGPU
  paged-attention, paged-chunked-prefill-attention, int8-kv-cache-attention.
  (2) any split-KV / FlashDecoding kernel that must run under a static
  launch config (CUDA Graphs) or with mixed sequence lengths in one
  batch. Pairs with W02: W02 fixes the split *size* for determinism,
  W09 balances the split *assignment* for load.
- **Does not apply:** (1) dense contiguous KV where a block list is pure
  overhead; (2) single-sequence launches with uniform length, where
  there is nothing to balance.
- **CUDA translation:** (1) KV stored as blocks of B tokens
  (B = 16/32/64) with a block table per sequence (array of block
  indices); the attention kernel iterates the block table, not a dense
  range; per-block scale/zero-point metadata lives alongside the block.
  (2) a persistent kernel (G22) with a fixed grid; a small dispatcher
  assigns (query-block, KV-split) work items from a queue so long
  sequences get more CTAs and short ones fewer — the grid never changes,
  the *assignment* does. The JIT-compiled attention templates in the
  paper have no LeetGPU equivalent (hand-written CUDA instead) — do not
  try to replicate the JIT part.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Formats and scheduling are
  arch-independent; the underlying attention kernel uses the per-arch
  MMA path.
- **Impact:** 29–69% inter-token-latency reduction vs compiler backends,
  28–30% latency reduction for long-context inference, 13–17% speedup
  for parallel generation (FlashInfer paper, SGLang/vLLM/MLC integration).
- **Source:** Ye et al., "FlashInfer: Efficient and Customizable Attention
  Engine for LLM Inference Serving", MLSys 2025,
  https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html
- **Coverage:** NEW. No doc mentions block-sparse KV formats or
  CUDA-Graph-compatible load balancing.

### W10 — FlashAttention-4 backward: 2-CTA DSMEM dS exchange + deterministic backward

- **What:** The backward-pass half of FlashAttention-4, which the forward
  coverage does not describe. On Blackwell the tensor-core throughput
  doubled while exp units and shared-memory bandwidth stayed flat, so
  FA4 moves the backward's reduction off shared memory: the dQ MMA's
  reduction axis is split between 2 CTAs, and the two CTAs exchange
  halves of dS through **distributed shared memory (DSMEM)** instead of
  going through HBM or a global atomic. Warp roles are specialized in
  the backward too (dedicated load / MMA / compute / dQ-reduce warps).
  FA4 also ships a **deterministic backward** option (fixed reduction
  order, no atomics) — the forward coverage in the docs never mentions
  it. The design driver is the asymmetric scaling itself: when MMA gets
  2× faster and nothing else does, softmax, SMEM traffic and atomics
  become the bottleneck, and the fix is to move work off SMEM/ atomics
  (TMEM accumulators, 2-CTA MMA, software exp — see book §1.8 for the
  exp half).
- **When:** attention-backward kernels on sm_100 — LeetGPU
  softmax-attention-backward and any attention backward where the dQ
  reduction dominates. The deterministic-backward option is the W01
  story for the backward pass.
- **Does not apply:** forward attention (covered by book §2.11 + G38);
  sm_90/sm_121, which have no 2-CTA/DSMEM — there, do the deterministic
  backward with a fixed-order tree reduction (W01) instead; small
  problems where 2-CTA overhead exceeds the SMEM saving.
- **CUDA translation:** sm_100 only — cluster dims (2,1,1),
  `cta_group::2`, both CTAs issue their half of the dQ MMA, then
  exchange dS halves via `mapa.shared::cluster` (DSMEM) and combine in
  registers/TMEM; the epilogue reads TMEM via `tcgen05.ld`. For the
  deterministic backward: fixed split sizes (W02) + fixed-order
  tree combine, no `atomicAdd` on dQ/dK/dV partials.
- **Arch:** sm_100 ✓ (2-CTA + DSMEM + TMEM) · sm_90 ✗ (no 2-CTA, no
  DSMEM, no TMEM — use fixed-order tree reduction for the deterministic
  backward) · sm_121 ✗ (no clusters/DSMEM — same fallback).
- **Impact:** FA4 overall: up to 1,613 TFLOPs/s BF16 on B200 (71%
  utilization), 1.3× cuDNN 9.13, 2.7× Triton (FA4 paper). Deterministic
  backward runs at ~75% of the nondeterministic 1-CTA backward speed —
  unverified against the paper text (secondary summary of the paper).
- **Source:** Zadouri et al., "FlashAttention-4: Algorithm and Kernel
  Pipelining Co-Design for Asymmetric Hardware Scaling", MLSys 2026,
  arXiv:2603.05451
- **Coverage:** BORDERLINE — partially covered by book §2.11 (five warp
  types + persistent kernel + tile dispatcher, forward-focused) and
  G38/T11 (2-SM MMA generally). This adds the backward-specific
  mechanism: the 2-CTA DSMEM dS exchange and the deterministic-backward
  option.

---

## Memory movement and tiling

### W11 — Hilbert-curve tile rasterization (2D space-filling tile order)

- **What:** Order the CTA tile grid along a **Hilbert space-filling
  curve** instead of row-major or strip order. Strip rasterization
  (G60) gives 1D locality — neighbouring CTAs share tiles along one
  axis only. A Hilbert curve is locality-preserving in 2D: tiles that
  are close on the curve are close in both M and N, so concurrently
  running CTAs share *both* A-row tiles and B-column tiles in L2. The
  effect is strongest on large square GEMMs where the working set
  exceeds L2 in both dimensions. (With persistent kernels, apply the
  curve to the *work-queue order*, not the block index — same rule as
  G60.)
- **When:** large GEMMs / convs where the tile working set exceeds L2
  (24 MB on GB10, so the threshold is low there) and the tile grid is
  roughly square. The cuBLAS-beating H100 worklog used Hilbert curves
  as its final rasterization step.
- **Does not apply:** tiny problems that fit in L2 anyway; skinny GEMMs
  where one dimension is a single tile (strip order is already optimal);
  kernels where the tile order is constrained by something else
  (e.g. stream-K work distribution, which owns the schedule).
- **CUDA translation:** compute each CTA's (m_tile, n_tile) from its
  linear index via a Hilbert index (bit-interleave with rotations —
  the standard `hilbert_xy2d` bit trick, ~10 integer ops, computed once
  per CTA at launch); or precompute the order in a small lookup table
  on the host for the given grid. Group size is tuned to L2 capacity
  (same tuning as G60, but the curve uses L2 better per group).
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Pure scheduling; no
  arch-specific instruction. Matters *more* on sm_121 because L2 is
  smallest (24 MB).
- **Impact:** the worklog's final kernel reached 764 TFLOPs, +7% over
  cuBLAS at N=4096 (+2% at N=512) on H100 — the Hilbert step is one of
  several optimizations in that number, not isolated.
- **Source:** Pranjal Shankhdhar, "Outperforming cuBLAS on H100: A
  Worklog", https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog
- **Coverage:** BORDERLINE — partially covered by G60 (tile scheduling /
  rasterization, strip order + CUTLASS rasterizers). This adds the
  2D space-filling order, which G60 does not mention.

---

## Attention architecture

### W12 — Multi-head latent attention (MLA): low-rank KV compression + absorbed projections

- **What:** Compress the KV cache into a low-rank **latent vector**
  instead of caching full keys and values. Each token's K and V are
  produced from a shared latent `c = W_down · h` (dimension d_latent,
  much smaller than n_kv_heads · d_head); the cache stores only `c`.
  At attention time the up-projections are *absorbed* into the query
  projection: since attention is `softmax(Q Kᵀ) V` and K, V are both
  linear in `c`, the matrices `W_K^up` and `W_V^up` can be folded into
  `W_Q` and the output projection respectively, so the decode kernel
  never materializes K or V at all — it works directly on the cached
  latent. RoPE is applied to a separate *decoupled* shared key, not
  folded into the absorbed projection (absorbing through RoPE is
  invalid — RoPE is position-dependent). The result is a decode kernel
  whose KV traffic per token is d_latent (+ the small decoupled key)
  instead of 2 · n_kv_heads · d_head.
- **When:** decode / KV-cache-bound attention where the cache dominates
  traffic — LeetGPU paged-attention, int8-kv-cache-attention,
  fused-qkv-rope-kv-cache-update, and the multi-head-latent-attention
  challenge (#114) itself. The absorption is the kernel technique;
  the latent cache layout is the data-structure half.
- **Does not apply:** prefill where K/V are computed fresh and the cache
  is not the bottleneck; specs that fix the KV layout; models without a
  low-rank KV structure (the latent dimension is a model property, not
  something the kernel invents).
- **CUDA translation:** cache layout — one latent vector per token
  (plus the decoupled RoPE key); decode kernel — load the latent,
  compute scores with the absorbed query projection (`Q_abs = W_Q_abs ·
  h`, where `W_Q_abs` already contains the folded `W_K^up`), i.e. a
  GEMV against the latent cache, then the output projection with the
  folded `W_V^up`. The absorbed projections are computed once on the
  host (or in a setup kernel) — the hot kernel just uses them. Do not
  materialize K/V in registers or smem at any point.
- **Arch:** sm_90 ✓ · sm_100 ✓ · sm_121 ✓. Layout + algebra, not ISA;
  the decode GEMV is memory-bound on all three.
- **Impact:** KV cache per token shrinks by the latent compression ratio
  (the paper's central claim — MLA is what makes DeepSeek-V2's
  inference cheap); exact ratio unverified from the abstract.
- **Source:** DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and
  Efficient Mixture-of-Experts Language Model", arXiv:2405.04434 (MLA
  section)
- **Coverage:** NEW. No doc mentions latent attention or absorbed
  projections (index: 0 hits for "latent attention" / "multi-head
  latent"). GQA is covered in the docs; MLA is the missing sibling.

---

## Capability matrix

| Technique | sm_90 (Hopper) | sm_100 (B200) | sm_121 (GB10) |
|---|---|---|---|
| W01 Batch-invariant kernels | ✓ | ✓ | ✓ |
| W02 Fixed-split-size split-KV | ✓ | ✓ | ✓ |
| W03 KIVI asymmetric KV quant | ✓ | ✓ | ✓ |
| W04 QuaRot Hadamard rotation | ✓ | ✓ | ✓ |
| W05 FP8 stochastic rounding | ✓ | ✓ | ✓ |
| W06 MInference sparse patterns | ✓ | ✓ | ✓ |
| W07 NSA 3-branch sparse attn | ✓ | ✓ | ✓ |
| W08 DSA learned indexer | ✓ (FP8 scoring) | ✓ (FP8/FP4 scoring) | ✓ (FP8 scoring) |
| W09 FlashInfer block-sparse KV | ✓ | ✓ | ✓ |
| W10 FA4 backward 2-CTA DSMEM | ✗ (tree-reduction fallback) | ✓ | ✗ (tree-reduction fallback) |
| W11 Hilbert-curve rasterization | ✓ | ✓ | ✓ (matters most — smallest L2) |
| W12 MLA latent KV + absorption | ✓ | ✓ | ✓ |

Notes: W10 is the only sm_100-only entry (2-CTA/DSMEM/TMEM). W08's FP4
scoring is sm_100-only; the pattern itself is arch-independent. Everything
else is scheduling, layout or plain FP arithmetic and applies on all three
— the per-arch work is the usual MMA-path and tile-size choice, not the
technique itself.

## How to choose (checklist)

1. **Is the kernel's output sensitive to batch size or chunking?**
   → W01 (fixed reduction order, one config for all shapes); if it
   splits KV, W02 (fix the split size, not the count).
2. **Is the KV cache the bottleneck?** → W03 (asymmetric quant: keys
   per-channel, values per-token); W12 (latent cache + absorbed
   projections); W09 (block-sparse KV format + block table).
3. **Is low-precision accuracy blocked by outliers?** → W04 (rotate
   them away with Hadamard; fuse into weights, online WHT for K/V);
   W05 (stochastic rounding on the FP8 cast — measure first).
4. **Is the attention matrix mostly empty?** → W06 (one pattern per
   head: A-shape / Vertical-Slash / Block-Sparse); W07 (all three
   branches: compress + select + window); W08 (learned indexer when no
   fixed pattern captures the sparsity).
5. **Is the launch config static (CUDA Graphs) or the batch ragged?**
   → W09 (balance by splitting KV, never by changing the launch).
6. **Is it an attention backward on sm_100?** → W10 (2-CTA DSMEM dS
   exchange; deterministic backward via fixed-order combine). On
   sm_90/sm_121, W01's tree reduction instead.
7. **Is it a large square GEMM?** → W11 (Hilbert-curve tile order) on
   top of G60; tune the group size to L2 (24 MB on GB10).
8. **Before claiming any of these:** benchmark before/after in the
   transcript, on the same shapes, and record the verdict in
   TECHNIQUE_COVERAGE.md — including rejections with the structural
   reason (same rule as the G/T/M evaluations).

## Checked, already covered (one line each)

- Stream-K (Osama et al., arXiv:2301.03598) — G59 (+ T33).
- Split-K for GEMM — G58 (+ T-doc split-K entry).
- Single-pass decoupled look-back scan (Merrill & Garland, NVR-2016-002)
  — G62.
- Persistent kernels + work queues — G22 (+ Modular CLC persistent kernel).
- PDL (programmatic dependent launch) — G52 (+ G76).
- TMA multicast — G51 (+ T07/T14).
- tcgen05 + TMEM, 2-SM MMA — G38 / T11 / T12 (+ M05/M06/M07).
- Warp specialization + ping-pong vs cooperative scheduling — T04 / T09
  (+ book §2.11, Modular warp specialization).
- Roofline model — G78 (+ G82 benchmarking discipline).
- Online softmax — book §1.1/§6.3.1/§8.2.4 (+ G61).
- FlashAttention 1/2 — book §2 (+ G61).
- FlashAttention-3 (TMA async, warp specialization, FP8 block
  quantization + incoherent processing) — book §2.10; incoherent
  processing is the same Hadamard idea as W04.
- FlashAttention-4 softmax tricks (conditional rescaling, software
  cubic-polynomial exp) — book §1.8; FA4 five warp types + persistent
  kernel + tile dispatcher — book §2.11.
- AWQ (per-channel scaling, salient-weight protection) — book §8.10.
- GPTQ (second-order error compensation across a row) — book §8.11.
- SmoothQuant (activation→weight outlier migration for W8A8) — book
  §8.10 mechanism (per-channel scaling); INT8 GEMM itself — G-doc
  quantized matmul / `__dp4a`.
- Grouped / batched GEMM scheduling, uneven groups, stream-K across
  groups — G69 (+ T-doc); DeepGEMM's masked-layout grouped GEMM is a
  serving variant of the same scheduling (mask tensor for CUDA-graph
  decode).
- FP4 block scaling, MXFP4/NVFP4, UE8M0 packed scales — book §5.14 +
  §8.x; FP8 E4M3/E5M2 + MX formats — book + G-doc quantization entries.
- TMA + mbarrier producer–consumer pipeline — T02 / T03 (+ M01).
- Thread-block clusters + DSMEM — G50 / T06.
- Shared-memory swizzle — G12 (+ M10); Triton grouped tile ordering is
  the same idea — G60.
- Tile scheduling / rasterization, strip order — G60 (W11 adds the
  Hilbert order).
- Nsight Compute / Nsight Systems + benchmarking discipline (warmup, lock
  clocks, median, roofline comparison) — G79 / G81 / G82.
- SASS inspection (`cuobjdump`, prove the instruction landed) — G80.
- NCCL collectives, ring/tree algorithms (host-side) — G75 (+ book §10);
  PagedAttention block-table layout — referenced in the T-doc's
  problem→technique map (Paged KV attention); the serving design is out
  of scope, the kernel side is the already-solved paged-attention
  challenge.
- CuTe layout algebra — book §10 + G12 swizzle.
- Grouped-query attention (GQA) — G-doc attention entries (index:
  "grouped-query" hits).
- CUTLASS 3.x design / collective structure — G-doc CUTLASS entries;
  Hopper/Blackwell tuning guides, PTX ISA, NVCC, CUDA Best Practices —
  background reference for G/T entries, not techniques.
- Efficient matrix transpose / parallel reduction foundations — G-doc
  reduction/transpose entries.
- Volkov "reason from measured behavior, not occupancy" — G78 / G82.
- siboehm matmul ladder, Gordic matmul anatomy, CUTLASS TMA tutorial,
  tcgen05-for-dummies — worked implementations of covered techniques
  (register/2D tiling, TMA, wgmma/tcgen05, persistent scheduling).

## Out of scope (serving systems, distributed, other hardware — one line each)

- Scheduling / continuous batching: Orca (iteration-level scheduling),
  Sarathi-Serve (chunked prefills), SGLang, vLLM, TensorRT-LLM (engines
  as systems).
- KV-cache systems (serving-side): CacheGen (KV compression for
  transfer), Jenga (per-layer KV allocation).
- Speculative decoding algorithms: Leviathan/Chen, Medusa (prediction
  heads), EAGLE / EAGLE-3 (feature-level drafting) — drafting algorithms,
  not kernel techniques; the verification kernel is already solved as
  speculative-decoding-verification.
- Structured decoding / fairness: guided generation, XGrammar, fairness
  in serving.
- Distributed inference: Megatron-LM (tensor parallelism), NCCL
  device-initiated communication (LSA / multimem / GIN — multi-GPU
  only, no single-GPU LeetGPU use), GShard, DeepEP, EPLB,
  MegaScale-Infer, DistServe, Splitwise, Mooncake, NIXL, Dynamo,
  Ring Attention, multi-node NVLink tuning, Ultra Ethernet, UALink.
- Production systems / benchmarks: Clockwork, ServerlessLLM, Gateway API
  Inference Extension, llm-d, MLPerf Inference, Etalon (serving SLOs),
  ServeGen, BurstGPT, KernelBench, KernelBench-Verified,
  FlashInfer-Bench, SOL-ExecBench, KernelGuard.
- Other hardware stacks: ROCm Composable Kernel, AITER, HipKittens,
  Pallas, NKI, TPU (v1/v4/Ironwood), Trainium/Inferentia, CDNA 4 / MI350.
- Programming models (not raw CUDA): Triton paper/tutorials/Linear
  Layouts, CUDA Tile / Tile IR, Gluon (watchlist), CuTe-DSL as a
  language (FA4 is written in it — the techniques transfer, the
  language does not).
- Future-hardware watchlist: NVIDIA Rubin, AMD MI455X/Helios, Google
  TPU 8t/8i, inference ASICs / processing-in-memory / analog / photonic.
- Background / textbooks: "Attention Is All You Need", "Programming
  Massively Parallel Processors", "How to Scale Your Model: Inference",
  Transformer Inference Arithmetic, Efficiently Scaling Transformer
  Inference, GPU Mode lectures, "Start here" readings.

## Unverified items (do not assert as fact)

- W05 FP8 stochastic rounding: mechanism detail and numbers — the
  DeepGEMM README only lists support; nothing measured.
- W08 DSA: no isolated kernel number in the V3.2 abstract; indexer
  training detail not read.
- W10 deterministic backward at ~75% of nondeterministic speed:
  secondary summary of the FA4 paper, not verified against the paper
  text.
- W12 MLA: exact KV-cache compression ratio — not verified from the
  abstract.
- B200 L2 size: disputed between sources (126 MB vs 192 MB) — neither
  asserted anywhere in this digest.
